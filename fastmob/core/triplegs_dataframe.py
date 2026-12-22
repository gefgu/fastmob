"""Triplegs — movement segments between staypoints.

`Triplegs.from_positionfixes` builds them in these steps:

1. `fastmob.preprocessing.segment(method="stop")` splits each user's positionfixes into alternating stop and moving
   runs (``segment_id``), with the stop-detection parameters of `Positionfixes.generate_staypoints`.
2. A run whose first timestamp equals a staypoint's ``started_at`` (for the same user) is a stop: both come from the
   same detector with the same parameters. The other runs are the triplegs.
3. A stop run also holds the transition rows where the user arrives and leaves, so a moving run on its own is cut
   short. Each tripleg therefore starts when the stop before it ends and finishes when the stop after it starts.
4. Its length sums the Haversine distances between consecutive points in the Rust kernel
   ``tripleg_lengths_attributed``, which also counts the hop into a stop towards the tripleg.

A tripleg does not record which staypoints bracket it; `Trips.from_triplegs` recovers that from the times.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw

from fastmob._core import tripleg_lengths_attributed
from fastmob.utils._common import (
    _as_arrow,
    _as_naive_utc,
    _narwhals_safe_value,
    _plain_ids,
    _require_columns,
    _restore_ids,
)

from ._hierarchy_common import _UID_CODE_COL, _with_uid_codes
from .base import BaseDataFrame

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from .positionfixes_dataframe import Positionfixes
    from .staypoints_dataframe import Staypoints
    from .trips_dataframe import Trips

_REQUIRED_COLUMNS = ["tripleg_id", "started_at", "finished_at", "length_km", "duration_s"]


class Triplegs(BaseDataFrame):
    """One row per tripleg (a movement segment between two staypoints).

    ``.df`` is the per-tripleg summary table: ``tripleg_id``, ``started_at``,
    ``finished_at``, ``length_km``, ``duration_s``, ``mean_speed_kmh``, plus
    ``uid_col`` when present. ``tripleg_id`` is the run number from
    `fastmob.preprocessing.segment`, so it is unique within a user, not across
    users. The points of each tripleg are not kept.

    Parameters
    ----------
    df : dataframe
        Source data; any Narwhals-compatible eager backend.
    uid_col : str, optional
        User-ID column name.
    validate : bool, optional
        When True (default), check that required columns are present.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Triplegs
    >>> legs = Triplegs(pd.DataFrame({
    ...     "tripleg_id": [0],
    ...     "started_at": pd.to_datetime(["2020-01-01 08:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 08:30"]),
    ...     "length_km": [2.5],
    ...     "duration_s": [1800.0],
    ...     "mean_speed_kmh": [5.0],
    ... }))
    >>> legs.predict_transport_mode()["mode"].tolist()
    ['slow_mobility']
    """

    def __init__(self, df: IntoDataFrame, uid_col: str | None = None, validate: bool = True) -> None:
        super().__init__(df)
        self.uid_col = uid_col
        if validate:
            _require_columns(nw.from_native(df, eager_only=True), _REQUIRED_COLUMNS, "Triplegs")

    def predict_transport_mode(
        self,
        method: str = "simple-coarse",
        categories: dict[float, str] | None = None,
    ) -> Triplegs:
        """Classify each tripleg's transport mode from its average speed.

        See `fastmob.preprocessing.predict_transport_mode`.

        Parameters
        ----------
        method : str, optional
            Classification method. Default is ``"simple-coarse"``.
        categories : dict or None, optional
            Custom speed-to-mode categories.

        Returns
        -------
        Triplegs
            Copy with a ``mode`` column.

        Examples
        --------
        >>> classified = triplegs.predict_transport_mode()  # doctest: +SKIP
        """
        from ..preprocessing import predict_transport_mode

        return predict_transport_mode(self, method=method, categories=categories)

    def calculate_modal_split(
        self,
        freq: str | None = None,
        metric: str = "count",
        per_user: bool = False,
        normalize: bool = False,
    ) -> IntoDataFrame:
        """Aggregate this ``mode``-labeled table into a modal-split table.

        See `fastmob.preprocessing.calculate_modal_split`.

        Parameters
        ----------
        freq : str, optional
            Time bucket of ``started_at``: ``"hour"``, ``"day"``, ``"week"`` or ``"month"``. None for none.
        metric : str, optional
            ``"count"`` of triplegs, ``"distance"`` (km) or ``"duration"`` (seconds).
        per_user : bool, optional
            Whether to split per user.
        normalize : bool, optional
            Whether to turn the values into shares.

        Returns
        -------
        DataFrame
            Modal split aggregated by the requested frequency and metric.

        Examples
        --------
        >>> modal_split = classified_triplegs.calculate_modal_split(metric="count")  # doctest: +SKIP
        """
        from ..preprocessing import calculate_modal_split

        return calculate_modal_split(self, freq=freq, metric=metric, per_user=per_user, normalize=normalize)

    def generate_trips(self, staypoints: Staypoints, gap_threshold_min: float = 15.0) -> Trips:
        """Group consecutive triplegs into trips.

        See `fastmob.core.trips_dataframe.Trips.from_triplegs`.

        Parameters
        ----------
        staypoints : Staypoints
            Staypoints with an ``activity`` column.
        gap_threshold_min : float, optional
            Has no effect.

        Returns
        -------
        Trips
            One row per trip.

        Examples
        --------
        >>> trips = triplegs.generate_trips(activity_staypoints)  # doctest: +SKIP
        """
        from .trips_dataframe import Trips

        return Trips.from_triplegs(self, staypoints, gap_threshold_min=gap_threshold_min)

    @staticmethod
    def from_positionfixes(
        positionfixes: Positionfixes,
        staypoints: Staypoints,
        gap_threshold_min: float = 15.0,
        **stop_kwargs: Any,
    ) -> Triplegs:
        """Derive triplegs from positionfixes + already-generated staypoints.

        1. Split the fixes into stop and moving runs (`fastmob.preprocessing.segment`).
        2. Summarise each run by its user, first and last time (`_summarise_runs`).
        3. Stretch each run over the gap to its neighbours (`_add_door_to_door_times`).
        4. Flag the runs that are staypoints (`_add_stop_flags`).
        5. Sum the length of each run (`_run_lengths`).
        6. Keep the moving runs and add duration and mean speed (`_triplegs_table`).

        Parameters
        ----------
        positionfixes : Positionfixes
            The raw GPS fixes.
        staypoints : Staypoints
            Stops detected on those fixes.
        gap_threshold_min : float, optional
            Accepted for a future gap-based splitting; has no effect.
        **stop_kwargs
            Overrides of the parameters of `fastmob.preprocessing.segment` (``stop_radius_km``,
            ``minutes_for_a_stop``, ...).

        Returns
        -------
        Triplegs
            Movement segments derived from the raw fixes and stops.

        Examples
        --------
        >>> triplegs = Triplegs.from_positionfixes(positionfixes, staypoints)  # doctest: +SKIP
        """
        from ..preprocessing import segment

        del gap_threshold_min

        uid_col = positionfixes.uid_col
        datetime_col = positionfixes.datetime_col
        lat_col = positionfixes.lat_col
        lng_col = positionfixes.lng_col

        segmented = segment(
            positionfixes.df,
            method="stop",
            datetime_col=datetime_col,
            lat_col=lat_col,
            lng_col=lng_col,
            uid_col=uid_col,
            **_stop_parameters(staypoints, stop_kwargs),
        )
        source = nw.from_native(segmented, eager_only=True)
        fixes = _as_naive_utc(_plain_ids(source, uid_col), datetime_col)
        fixes = fixes.sort(([uid_col] if uid_col else []) + [datetime_col])
        fixes = _with_uid_codes(fixes, uid_col)

        runs = _summarise_runs(fixes, uid_col, datetime_col)
        runs = _add_door_to_door_times(runs, uid_col)
        runs = _add_stop_flags(runs, staypoints, uid_col)
        lengths = _run_lengths(fixes, runs, lat_col, lng_col)

        table = _restore_ids(_triplegs_table(runs, lengths).to_native(), source, uid_col)
        return Triplegs(table, uid_col=uid_col)


def _stop_parameters(staypoints: Staypoints, overrides: dict[str, Any]) -> dict[str, Any]:
    """Return the `segment` arguments that reproduce the stops recorded on ``staypoints``, then apply ``overrides``."""
    params = getattr(staypoints, "parameters", {}) or {}
    stop_parameters: dict[str, Any] = {
        "stop_radius_km": params.get("spatial_radius_km", 0.2),
        "minutes_for_a_stop": params.get("minutes_for_a_stop", 20.0),
    }
    for name in ("no_data_for_minutes", "min_speed_kmh"):
        if name in params:
            stop_parameters[name] = params[name]
    stop_parameters.update(overrides)
    return stop_parameters


def _summarise_runs(fixes: nw.DataFrame, uid_col: str | None, datetime_col: str) -> nw.DataFrame:
    """One row per ``(user, segment_id)`` with its first and last time, ordered chronologically within each user."""
    user = [uid_col] if uid_col else []
    runs = fixes.group_by(user + [_UID_CODE_COL, "segment_id"]).agg(
        nw.col(datetime_col).min().alias("started_at"),
        nw.col(datetime_col).max().alias("finished_at"),
    )
    # group_by guarantees no row order, and the shifts that follow need one. segment_id increases with time.
    return runs.sort(user + ["segment_id"])


def _add_door_to_door_times(runs: nw.DataFrame, uid_col: str | None) -> nw.DataFrame:
    """Add each run's start and end as if it reached its neighbours.

    ``__bracketed_started_at__`` is the previous run's ``finished_at`` and ``__bracketed_finished_at__`` the next
    run's ``started_at``; a user's first and last run keep their own times. Without this a moving run is cut short,
    sometimes to a single point with no duration but a real length (see the module docstring).
    """
    prev_finished = nw.col("finished_at").shift(1)
    next_started = nw.col("started_at").shift(-1)
    if uid_col:
        # The rows are sorted by user, so a neighbour of another user is no neighbour. PyArrow has no `shift().over()`.
        code = nw.col(_UID_CODE_COL)
        prev_finished = nw.when(code == code.shift(1)).then(prev_finished)
        next_started = nw.when(code == code.shift(-1)).then(next_started)
    runs = runs.with_columns(
        prev_finished.alias("__prev_finished_at__"),
        next_started.alias("__next_started_at__"),
    )
    return runs.with_columns(
        nw.col("__prev_finished_at__").fill_null(nw.col("started_at")).alias("__bracketed_started_at__"),
        nw.col("__next_started_at__").fill_null(nw.col("finished_at")).alias("__bracketed_finished_at__"),
    ).drop("__prev_finished_at__", "__next_started_at__")


def _add_stop_flags(runs: nw.DataFrame, staypoints: Staypoints, uid_col: str | None) -> nw.DataFrame:
    """Add ``__is_stop__``: True for the runs whose user and first time match a staypoint."""
    user = [uid_col] if uid_col else []
    # Join on integer milliseconds: backends can carry different datetime precisions (e.g. Polars microseconds against
    # a nanosecond column), which a join on the datetime columns rejects as a type mismatch.
    runs = runs.with_columns(nw.col("started_at").dt.timestamp("ms").alias("__started_at_ms__"))
    stops = nw.from_native(staypoints.df, eager_only=True)
    stop_keys = (
        _as_naive_utc(_plain_ids(stops, uid_col), staypoints.started_at_col)
        .select(user + [staypoints.started_at_col])
        .with_columns(
            nw.col(staypoints.started_at_col).dt.timestamp("ms").alias("__started_at_ms__"),
            nw.lit(True).alias("__is_stop__"),
        )
        .select(user + ["__started_at_ms__", "__is_stop__"])
    )
    return (
        runs.join(stop_keys, on=user + ["__started_at_ms__"], how="left")
        .with_columns(nw.col("__is_stop__").fill_null(value=False).cast(nw.Boolean))
        .drop("__started_at_ms__")
    )


def _run_lengths(fixes: nw.DataFrame, runs: nw.DataFrame, lat_col: str, lng_col: str) -> nw.DataFrame:
    """Sum the consecutive-point Haversine distances of each ``(user, segment_id)`` run.

    The Rust kernel counts each distance towards the run of its later point, except the hop into a stop, which was
    travelled during the previous run and counts there.

    Parameters
    ----------
    fixes : narwhals.DataFrame
        Positionfixes ordered by user and time, with ``segment_id`` and the uid code column.
    runs : narwhals.DataFrame
        One row per run, with its ``__is_stop__`` flag.
    lat_col : str
        Latitude column of ``fixes``.
    lng_col : str
        Longitude column of ``fixes``.

    Returns
    -------
    narwhals.DataFrame
        The uid code, ``segment_id`` and ``length_km`` of each run.

    Examples
    --------
    >>> lengths = _run_lengths(fixes, runs, "lat", "lng")  # doctest: +SKIP
    """
    keys = [_UID_CODE_COL, "segment_id"]
    if len(fixes) == 0:
        return nw.from_dict({col: [] for col in [*keys, "length_km"]}, backend=fixes.implementation)

    flagged = fixes.join(runs.select([*keys, "__is_stop__"]), on=keys, how="left").with_columns(
        nw.col("__is_stop__").fill_null(value=False).cast(nw.Boolean)
    )

    uid_codes, segment_ids, lengths_km = tripleg_lengths_attributed(
        _as_arrow(flagged.get_column(_UID_CODE_COL)),
        _as_arrow(flagged.get_column("segment_id").cast(nw.Int64)),
        _as_arrow(flagged.get_column("__is_stop__")),
        _as_arrow(flagged.get_column(lat_col).cast(nw.Float64)),
        _as_arrow(flagged.get_column(lng_col).cast(nw.Float64)),
    )

    return nw.from_dict(
        {
            _UID_CODE_COL: _narwhals_safe_value(_as_arrow(uid_codes)),
            "segment_id": _narwhals_safe_value(_as_arrow(segment_ids)),
            "length_km": _narwhals_safe_value(_as_arrow(lengths_km)),
        },
        backend=fixes.implementation,
    ).with_columns(nw.col(_UID_CODE_COL, "segment_id").cast(nw.UInt32))  # PyArrow joins only on equal key types


def _triplegs_table(runs: nw.DataFrame, lengths: nw.DataFrame) -> nw.DataFrame:
    """Turn the moving runs into the `Triplegs` table: door-to-door times, length, duration and mean speed."""
    triplegs = (
        runs.filter(~nw.col("__is_stop__"))
        .drop("__is_stop__", "started_at", "finished_at")
        .rename({"__bracketed_started_at__": "started_at", "__bracketed_finished_at__": "finished_at"})
    )
    triplegs = triplegs.join(lengths, on=[_UID_CODE_COL, "segment_id"], how="left")
    triplegs = triplegs.with_columns(nw.col("length_km").fill_null(0.0))
    duration_ms = nw.col("finished_at").dt.timestamp("ms") - nw.col("started_at").dt.timestamp("ms")
    triplegs = triplegs.with_columns((duration_ms / 1000.0).alias("duration_s"))
    triplegs = triplegs.with_columns(
        nw.when(nw.col("duration_s") > 0)
        .then(nw.col("length_km") / (nw.col("duration_s") / 3600.0))
        .otherwise(0.0)
        .alias("mean_speed_kmh")
    ).drop(_UID_CODE_COL)
    return triplegs.rename({"segment_id": "tripleg_id"})
