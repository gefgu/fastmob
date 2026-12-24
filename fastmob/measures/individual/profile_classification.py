"""Amichi et al. (2020) Routiner/Regular/Scouter profile classification.

Distinct from this package's `exploration_profiling`:
that function clusters on a single feature (``degree_of_return``) via a
dependency-free Rust KMeans/GMM kernel. This module clusters on **two**
standardized features (``[intermittency, degree_of_return]``) via a native
Rust K-Means kernel, alongside additional per-user descriptive metrics (regularity,
diversity, entropy, stationarity) useful for reporting. The two clusterings
are not expected to produce identical cluster assignments.
"""

from __future__ import annotations

import narwhals as nw
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from fastmob._core import cluster_standardized_kmeans_arrow
from fastmob.constants import ACTIVITY_CANDIDATES
from fastmob.utils._common import (
    _as_arrow,
    _detect_visit_columns,
    _drop_null_datetimes,
    _from_native,
    _parsed_datetimes,
    _plain_ids,
    _restore_ids,
    _sort_keeping_ties,
)

from .diversity import diversity
from .entropy import trajectory_entropy
from .mobility_profiling import _cluster_ids_by_mean, intermittance_and_degree_of_return
from .regularity import regularity

_CLUSTER_FEATURES = ["intermittency", "degree_of_return"]
# Given to the clusters in order of decreasing mean degree of return.
_PROFILE_NAMES = ("routiners", "regulars", "scouters")


def _stationarity(
    visits: nw.DataFrame,
    *,
    user_id_col: str,
    start_col: str,
    end_col: str,
) -> nw.DataFrame:
    """Compute the fraction of observed time each user spends stationary.

    1. Keeps the stays with a positive duration.
    2. Divides each user's total dwell time by the time from their first stay start to their last
       stay end.

    Parameters
    ----------
    visits : narwhals.DataFrame
        Stays.
    user_id_col : str
        User-ID column.
    start_col : str
        Stay start column.
    end_col : str
        Stay end column.

    Returns
    -------
    narwhals.DataFrame
        Columns ``[user_id_col, "stationarity"]``; null where the observed time is 0.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> stays = nw.from_native(pd.DataFrame({
    ...     "uid": [1, 1],
    ...     "start": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 03:00"]),
    ...     "end": pd.to_datetime(["2020-01-01 01:00", "2020-01-01 04:00"]),
    ... }), eager_only=True)
    >>> _stationarity(stays, user_id_col="uid", start_col="start", end_col="end").rows()
    [(1, 0.5)]
    """
    df = visits.with_columns(
        ((nw.col(end_col) - nw.col(start_col)).dt.total_seconds() / 60.0).alias("__duration_minutes__")
    )
    df = df.filter(nw.col("__duration_minutes__") > 0)

    # Aggregate each column on its own: Narwhals warns that pandas cannot push down an expression such as
    # `col.max() - col.min()` inside `.agg(...)`.
    per_user = df.group_by(user_id_col).agg(
        nw.col(end_col).max().alias("__span_end__"),
        nw.col(start_col).min().alias("__span_start__"),
        nw.col("__duration_minutes__").sum().alias("__dwell__"),
    )
    per_user = per_user.with_columns(
        ((nw.col("__span_end__") - nw.col("__span_start__")).dt.total_seconds() / 60.0).alias("__span__")
    )
    return per_user.select(
        user_id_col,
        nw.when(nw.col("__span__") == 0.0)
        .then(None)
        .otherwise(nw.col("__dwell__") / nw.col("__span__"))
        .alias("stationarity"),
    )


def _cluster_and_label(
    profiles: nw.DataFrame,
    *,
    n_clusters: int = 3,
    random_state: int = 0,
) -> nw.DataFrame:
    """Cluster users on ``[intermittency, degree_of_return]`` and name the clusters.

    1. Standardizes the two features and runs K-Means in Rust.
    2. Orders the clusters by decreasing mean degree of return.
    3. Names them ``"routiners"``, ``"regulars"``, ``"scouters"``, or ``"cluster_0"``,
       ``"cluster_1"``, ... when more than 3 clusters are asked for.

    Parameters
    ----------
    profiles : narwhals.DataFrame
        One row per user with the two features.
    n_clusters : int, optional
        Number of clusters.
    random_state : int, optional
        K-Means seed.

    Returns
    -------
    narwhals.DataFrame
        ``profiles`` with a ``profile`` column.

    Examples
    --------
    >>> import narwhals as nw, pandas as pd
    >>> df = nw.from_native(
    ...     pd.DataFrame({"intermittency": [2.0, 2.0, 9.0], "degree_of_return": [1.4, 1.4, 0.1]}), eager_only=True
    ... )
    >>> _cluster_and_label(df, n_clusters=2).get_column("profile").to_list()
    ['routiners', 'routiners', 'regulars']
    """
    first = pa.array(_as_arrow(profiles.get_column(_CLUSTER_FEATURES[0])), type=pa.float64())
    second = pa.array(_as_arrow(profiles.get_column(_CLUSTER_FEATURES[1])), type=pa.float64())
    labels = cluster_standardized_kmeans_arrow(first, second, n_clusters=n_clusters, seed=random_state).to_pylist()

    ranked = _cluster_ids_by_mean(profiles.get_column("degree_of_return").to_list(), labels, descending=True)
    names = (
        list(_PROFILE_NAMES[:n_clusters])
        if n_clusters <= len(_PROFILE_NAMES)
        else [f"cluster_{i}" for i in range(n_clusters)]
    )
    mapping = {cluster_id: names[rank] for rank, cluster_id in enumerate(ranked)}

    profile_values = [mapping[label] for label in labels]
    return profiles.with_columns(nw.new_series("profile", profile_values, backend=profiles.implementation))


def compute_profiles(
    visits: IntoDataFrame,
    *,
    user_id_col: str | None = None,
    location_id_col: str | None = None,
    start_col: str | None = None,
    end_col: str | None = None,
    purpose_col: str | None = None,
    n_clusters: int = 3,
    random_state: int = 0,
) -> IntoDataFrame:
    """Compute per-user mobility-profile metrics and assign profile labels.

    1. Resolves the columns, skips stays with a null start or end and sorts the rest by user and start.
    2. Computes intermittency and degree of return with `intermittance_and_degree_of_return`
       (gaps imputed), counting ``(location, purpose)`` pairs as places when there is a purpose
       column.
    3. Computes `regularity`, `diversity`, normalized `trajectory_entropy` and stationarity (dwell
       time over observed time) and joins them on the user.
    4. Clusters the users into Routiner/Regular/Scouter profiles (Amichi et al. 2020) on
       standardized ``[intermittency, degree_of_return]``.

    Parameters
    ----------
    visits : dataframe
        Stay-level table in any eager Narwhals backend: a user ID, a location ID, a stay start, a
        stay end and, optionally, a purpose or activity type.
    user_id_col : str, optional
        User-ID column; auto-detected when None.
    location_id_col : str, optional
        Location-ID column; auto-detected when None.
    start_col : str, optional
        Stay start column; auto-detected when None.
    end_col : str, optional
        Stay end column; auto-detected when None.
    purpose_col : str, optional
        Purpose column; auto-detected when None. It may be absent.
    n_clusters : int, optional
        Number of clusters. Up to 3 get the names ``"routiners"``, ``"regulars"`` and
        ``"scouters"``; above 3 they are ``"cluster_0"``, ``"cluster_1"``, ...
    random_state : int, optional
        Seed for K-Means.

    Returns
    -------
    dataframe
        One row per clustered user with columns ``[user_id_col, "intermittency",
        "degree_of_return", "regularity", "diversity", "entropy", "stationarity", "profile"]``,
        in the input's backend.

    Raises
    ------
    ValueError
        When a required column is not found, or fewer than ``n_clusters`` users have both
        clustering features.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.measures.individual import compute_profiles
    >>> rows = []
    >>> patterns = {
    ...     "u1": ["a", "b", "c", "d", "a", "b", "c", "d"],
    ...     "u2": ["a", "b", "a", "c", "a", "b", "a", "d"],
    ...     "u3": ["a", "a", "b", "a", "a", "a", "b", "a"],
    ... }
    >>> for uid, locations in patterns.items():
    ...     for i, location in enumerate(locations):
    ...         rows.append(
    ...             {
    ...                 "uid": uid,
    ...                 "start_timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(hours=i),
    ...                 "end_timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(hours=i, minutes=30),
    ...                 "location_id": location,
    ...             }
    ...         )
    >>> visits = pd.DataFrame(rows)
    >>> result = compute_profiles(visits, n_clusters=3, random_state=7)
    >>> sorted(result["profile"].unique())
    ['regulars', 'routiners', 'scouters']
    """
    nw_visits = _from_native(visits)
    user_id_col, location_id_col, purpose_col, start_col, end_col = _detect_visit_columns(
        nw_visits.columns,
        uid_col=user_id_col,
        location_col=location_id_col,
        start_col=start_col,
        end_col=end_col,
        purpose_col=purpose_col,
        purpose_candidates=ACTIVITY_CANDIDATES,
    )

    missing = [
        name
        for name, col in [
            ("user_id", user_id_col),
            ("location_id", location_id_col),
            ("start", start_col),
            ("end", end_col),
        ]
        if col is None
    ]
    if missing:
        raise ValueError(
            f"Could not detect required column(s): {missing}. Available columns: {nw_visits.columns}. "
            "Pass the column name(s) explicitly."
        )

    source = nw_visits
    nw_visits = _plain_ids(nw_visits, user_id_col, location_id_col, purpose_col)
    # The kernels return a categorical id for an enum one, and Polars does not join the two.
    enums = [
        name for name in (user_id_col, location_id_col, purpose_col) if isinstance(source.schema.get(name), nw.Enum)
    ]
    nw_visits = nw_visits.with_columns(nw.col(name).cast(nw.String) for name in enums)
    if purpose_col is not None and purpose_col in nw_visits.columns:
        location_token_col = "__location_token__"
        df = nw_visits.with_columns(
            nw.concat_str(
                [nw.col(location_id_col).cast(nw.String), nw.col(purpose_col).cast(nw.String)], separator="_"
            ).alias(location_token_col)
        )
    else:
        location_token_col = location_id_col
        df = nw_visits

    dated = _parsed_datetimes(_drop_null_datetimes(df, start_col, end_col), start_col, end_col)
    if len(dated) == 0:
        raise ValueError(f"need at least {n_clusters} users with finite profiling metrics, got 0")
    df = _sort_keeping_ties(dated, [user_id_col, start_col])

    profiles = intermittance_and_degree_of_return(
        df.to_native(), user_id_col=user_id_col, location_id_col=location_token_col, impute_gaps=True
    )
    profiles = _from_native(profiles).select([user_id_col, *_CLUSTER_FEATURES])

    metric_frames = [
        regularity(
            df.to_native(), user_id_col=user_id_col, location_id_col=location_id_col, location_type_col=purpose_col
        ),
        # The unsorted rows: `diversity` orders them itself and breaks ties by their input order.
        diversity(dated.to_native(), user_id_col=user_id_col, location_id_col=location_id_col, datetime_col=start_col),
        trajectory_entropy(
            df.to_native(),
            user_id_col=user_id_col,
            location_id_col=location_id_col,
            normalized=True,
        ),
        _stationarity(df, user_id_col=user_id_col, start_col=start_col, end_col=end_col).to_native(),
    ]
    for metric_df in metric_frames:
        profiles = profiles.join(_from_native(metric_df), on=user_id_col, how="left")

    # K-Means needs finite clustering features. Its starting centres depend on the row order, so fix that order.
    profiles = profiles.drop_nulls(subset=_CLUSTER_FEATURES).sort(user_id_col)
    if len(profiles) < n_clusters:
        raise ValueError(f"need at least {n_clusters} users with finite profiling metrics, got {len(profiles)}")

    labelled = _cluster_and_label(profiles, n_clusters=n_clusters, random_state=random_state).to_native()
    return _restore_ids(labelled, source, user_id_col)


compute_profiles.__module__ = "fastmob.measures.individual"
