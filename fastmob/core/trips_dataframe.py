"""Trips — one row per trip (a maximal run of consecutive triplegs separated
only by non-activity staypoints).

Requires `staypoints` to already carry an ``activity`` boolean column (see
`fastmob.preprocessing.create_activity_flag`): a trip boundary is defined as
a staypoint with ``activity=True``; everything between two activity
staypoints (including any short "waiting" staypoints along the way) forms
one trip -- matching trackintel's own `generate_trips` semantics.

The triplegs and staypoints are merged into one timeline per user with
Narwhals, which the Rust hierarchy kernel then scans (see
`Trips.from_triplegs`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw

from fastmob._core import trips_from_timeline
from fastmob.constants import NULL_I64
from fastmob.utils._common import (
    _as_arrow,
    _as_naive_utc,
    _drop_null_datetimes,
    _list_column_from_offsets,
    _narwhals_safe_value,
    _null_sentinel_to_none,
    _plain_ids,
    _require_columns,
    _restore_ids,
    _values_to_list,
)

from ._hierarchy_common import (
    _UID_CODE_COL,
    _id_or_sentinel,
    _uid_labels_by_code,
    _with_interval_datetimes,
    _with_uid_codes,
)
from .base import BaseDataFrame

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from .flow_dataframe import FlowDataFrame
    from .staypoints_dataframe import Staypoints
    from .tours_dataframe import Tours
    from .triplegs_dataframe import Triplegs

_REQUIRED_COLUMNS = ["trip_id", "started_at", "finished_at"]


class Trips(BaseDataFrame):
    """One row per trip: the travel from one activity staypoint to the next.

    ``.df`` columns: ``trip_id``, ``started_at``, ``finished_at``,
    ``origin_staypoint_id``, ``destination_staypoint_id``, ``tripleg_ids``
    (a list of the tripleg ids making up the trip), plus ``uid_col`` when
    present. ``origin_staypoint_id`` is null for a user's very first trip
    (no staypoint precedes it); ``destination_staypoint_id`` is null for a
    user's last trip if it never reaches another activity staypoint. Optional
    ``origin_location_id`` and ``destination_location_id`` columns identify
    globally comparable locations for sparse OD comparisons.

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
    >>> from fastmob.core import Trips
    >>> trips = Trips(pd.DataFrame({
    ...     "trip_id": [0, 1],
    ...     "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 17:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 08:30", "2020-01-01 17:40"]),
    ... }))
    >>> len(trips), trips["trip_id"].tolist()
    (2, [0, 1])
    """

    def __init__(self, df: IntoDataFrame, uid_col: str | None = None, validate: bool = True) -> None:
        super().__init__(df)
        self.uid_col = uid_col
        if validate:
            _require_columns(nw.from_native(df, eager_only=True), _REQUIRED_COLUMNS, "Trips")

    @staticmethod
    def from_triplegs(triplegs: Triplegs, staypoints: Staypoints, gap_threshold_min: float = 15.0) -> Trips:
        """Derive trips from triplegs + activity-flagged staypoints.

        1. Stack the triplegs and staypoints into one timeline, ordered by user and start time.
        2. Scan it in Rust: the triplegs between two activity staypoints form one trip, and those two staypoints are
           its origin and destination.
        3. Build one row per trip, with the location of each endpoint when the staypoints have a ``location_id``.

        Parameters
        ----------
        triplegs : Triplegs
            Movement segments to aggregate.
        staypoints : Staypoints
            Staypoints with an ``activity`` column.
        gap_threshold_min : float, optional
            Reserved compatibility parameter.

        Returns
        -------
        Trips
            Activity-to-activity trip summaries.

        Examples
        --------
        >>> trips = Trips.from_triplegs(triplegs, activity_staypoints)  # doctest: +SKIP
        """
        del gap_threshold_min  # reserved; the current method needs only the activity flag

        sp_nw = nw.from_native(staypoints.df, eager_only=True)
        sp_nw = _drop_null_datetimes(sp_nw, staypoints.started_at_col)
        if "activity" not in sp_nw.columns:
            raise ValueError(
                "Trips.from_triplegs requires staypoints to have an 'activity' column; "
                "run Staypoints.create_activity_flag() first"
            )

        uid_col = triplegs.uid_col
        source = nw.from_native(triplegs.df, eager_only=True)
        tl_nw = _plain_ids(source, uid_col)
        sp_nw = _plain_ids(sp_nw, uid_col)
        n_sp = len(sp_nw)
        sp_nw = sp_nw if "staypoint_id" in sp_nw.columns else sp_nw.with_row_index("staypoint_id")

        group_key = uid_col if uid_col else "__uid__"
        tl_ts, sp_ts = _timeline_tables(
            tl_nw, sp_nw, uid_col, group_key, staypoints.started_at_col, staypoints.finished_at_col
        )
        if n_sp == 0:
            return Trips(
                nw.from_dict(
                    {
                        **({uid_col: []} if uid_col else {}),
                        "trip_id": [],
                        "started_at": [],
                        "finished_at": [],
                        "origin_staypoint_id": [],
                        "destination_staypoint_id": [],
                        "tripleg_ids": [],
                    },
                    backend=tl_nw.implementation,
                ).to_native(),
                uid_col=uid_col,
            )

        timeline = nw.concat([tl_ts, sp_ts], how="diagonal").sort([group_key, "started_at"])
        timeline = timeline.with_columns(
            nw.col("activity").fill_null(value=False).cast(nw.Boolean),
            _id_or_sentinel(timeline, "staypoint_id"),
            _id_or_sentinel(timeline, "tripleg_id"),
            nw.col("started_at").dt.timestamp("us").cast(nw.Int64).alias("__started_at_us__"),
            nw.col("finished_at").dt.timestamp("us").cast(nw.Int64).alias("__finished_at_us__"),
        )
        timeline = _with_uid_codes(timeline, uid_col)
        code_to_uid = _uid_labels_by_code(timeline, group_key) if uid_col else {}

        (
            out_uid_codes,
            out_started_at_us,
            out_finished_at_us,
            out_origin_staypoint_id,
            out_destination_staypoint_id,
            tripleg_offsets,
            flat_tripleg_ids,
        ) = trips_from_timeline(
            _as_arrow(timeline.get_column(_UID_CODE_COL)),
            _as_arrow(timeline.get_column("__kind_code__")),
            _as_arrow(timeline.get_column("activity")),
            _as_arrow(timeline.get_column("staypoint_id")),
            _as_arrow(timeline.get_column("tripleg_id")),
            _as_arrow(timeline.get_column("__started_at_us__")),
            _as_arrow(timeline.get_column("__finished_at_us__")),
        )

        uid_codes_list = _values_to_list(out_uid_codes)
        origin_ids = _null_sentinel_to_none(_values_to_list(out_origin_staypoint_id), NULL_I64)
        destination_ids = _null_sentinel_to_none(_values_to_list(out_destination_staypoint_id), NULL_I64)
        tripleg_ids = _list_column_from_offsets(flat_tripleg_ids, tripleg_offsets)

        out_dict: dict[str, Any] = {
            "trip_id": list(range(len(uid_codes_list))),
            "__started_at_us__": _narwhals_safe_value(_as_arrow(out_started_at_us)),
            "__finished_at_us__": _narwhals_safe_value(_as_arrow(out_finished_at_us)),
            "origin_staypoint_id": origin_ids,
            "destination_staypoint_id": destination_ids,
            "tripleg_ids": tripleg_ids,
        }
        if uid_col:
            out_dict[uid_col] = [code_to_uid[code] for code in uid_codes_list]
        if "location_id" in sp_nw.columns:
            location_by_staypoint = dict(
                zip(sp_nw.get_column("staypoint_id").to_list(), sp_nw.get_column("location_id").to_list())
            )
            out_dict["origin_location_id"] = [location_by_staypoint.get(value) for value in origin_ids]
            out_dict["destination_location_id"] = [location_by_staypoint.get(value) for value in destination_ids]

        out = _with_interval_datetimes(nw.from_dict(out_dict, backend=tl_nw.implementation))
        column_order = ([uid_col] if uid_col else []) + [
            "trip_id",
            "started_at",
            "finished_at",
            "origin_staypoint_id",
            "destination_staypoint_id",
            "tripleg_ids",
        ]
        if "origin_location_id" in out_dict:
            column_order.extend(["origin_location_id", "destination_location_id"])
        return Trips(_restore_ids(out.select(column_order).to_native(), source, uid_col), uid_col=uid_col)

    def common_part_of_commuters(self, other: Trips) -> float:
        """Return the common part of commuters (CPC) score against another trip set.

        Endpoints are matched by location ID, so both sets need globally comparable ones.

        Parameters
        ----------
        other : Trips
            Reference trips.

        Returns
        -------
        float
            The score.

        Examples
        --------
        >>> score = trips.common_part_of_commuters(reference_trips)  # doctest: +SKIP
        """
        from fastmob.measures.evaluation.cpc import common_part_of_commuters

        return common_part_of_commuters(self, other)

    def common_part_of_links(self, other: Trips) -> float:
        """Return the common part of links score against another trip set.

        Parameters
        ----------
        other : Trips
            Reference trips.

        Returns
        -------
        float
            The score.

        Examples
        --------
        >>> score = trips.common_part_of_links(reference_trips)  # doctest: +SKIP
        """
        from fastmob.measures.evaluation.cpc import common_part_of_links

        return common_part_of_links(self, other)

    def common_part_of_commuters_distance(self, other: Trips) -> float:
        """Return the common part of commuters score of the trip-distance distributions (CPCD).

        Both trip sets need a ``distance_km`` column, which `from_triplegs` does not add.

        Parameters
        ----------
        other : Trips
            Reference trips, with ``distance_km``.

        Returns
        -------
        float
            The score.

        Examples
        --------
        >>> score = trips.common_part_of_commuters_distance(reference_trips)  # doctest: +SKIP
        """
        from fastmob.measures.evaluation.cpc import common_part_of_commuters_distance

        return common_part_of_commuters_distance(self, other)

    def to_flow_dataframe(self) -> FlowDataFrame:
        """Materialize this trip set as aggregated sparse OD flows.

        Trips with a missing endpoint location, or that end where they started, are left out. CPC does not call this
        method: it streams endpoint IDs straight to the Rust kernel. Use it only when an explicit FlowDataFrame is
        required.

        Returns
        -------
        FlowDataFrame
            Sparse OD flows aggregated from endpoint location IDs.

        Examples
        --------
        >>> flows = trips.to_flow_dataframe()  # doctest: +SKIP
        """
        from .flow_dataframe import FlowDataFrame

        df = nw.from_native(self.df, eager_only=True)
        required = ["origin_location_id", "destination_location_id"]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f"Trips is missing required CPC columns: {missing}")
        flows = (
            df.select("origin_location_id", "destination_location_id")
            .drop_nulls()
            .filter(nw.col("origin_location_id") != nw.col("destination_location_id"))
            .group_by("origin_location_id", "destination_location_id")
            .agg(nw.len().alias("flow"))
            .rename({"origin_location_id": "origin", "destination_location_id": "destination"})
        )
        return FlowDataFrame(flows.to_native())

    def generate_tours(self, staypoints_with_location: Staypoints) -> Tours:
        """Group consecutive trips into tours (round trips back to the same location).

        See `fastmob.core.tours_dataframe.Tours.from_trips`.

        Parameters
        ----------
        staypoints_with_location : Staypoints
            Staypoints carrying ``staypoint_id`` and ``location_id``.

        Returns
        -------
        Tours
            One row per round trip.

        Examples
        --------
        >>> tours = trips.generate_tours(staypoints_with_location)  # doctest: +SKIP
        """
        from .tours_dataframe import Tours

        return Tours.from_trips(self, staypoints_with_location)


def _timeline_tables(
    triplegs_nw: nw.DataFrame,
    staypoints_nw: nw.DataFrame,
    uid_col: str | None,
    group_key: str,
    started_at_col: str,
    finished_at_col: str,
) -> tuple[nw.DataFrame, nw.DataFrame]:
    """Bring triplegs and staypoints to common columns, ready to be stacked into one timeline.

    ``__kind_code__`` is 1 for a tripleg and 0 for a staypoint. Without a user column both get a constant
    ``group_key``. Times are cast to microseconds because the two tables can carry different precisions (e.g. Polars
    microseconds against a nanosecond column), which ``nw.concat`` rejects as a schema mismatch.
    """
    user = [nw.col(uid_col)] if uid_col else [nw.lit(0, dtype=nw.Int64).alias(group_key)]
    triplegs_nw = _as_naive_utc(triplegs_nw, "started_at", "finished_at")
    staypoints_nw = _as_naive_utc(staypoints_nw, started_at_col, finished_at_col)
    triplegs_part = triplegs_nw.select(
        *user,
        nw.col("tripleg_id"),
        nw.col("started_at").cast(nw.Datetime("us")),
        nw.col("finished_at").cast(nw.Datetime("us")),
        nw.lit(1, dtype=nw.UInt8).alias("__kind_code__"),
    )
    staypoints_part = staypoints_nw.select(
        *user,
        nw.col("staypoint_id"),
        nw.col("activity"),
        nw.col(started_at_col).cast(nw.Datetime("us")).alias("started_at"),
        nw.col(finished_at_col).cast(nw.Datetime("us")).alias("finished_at"),
        nw.lit(0, dtype=nw.UInt8).alias("__kind_code__"),
    )
    return triplegs_part, staypoints_part
