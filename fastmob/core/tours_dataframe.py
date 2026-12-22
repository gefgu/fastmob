"""Tours — one row per tour (a maximal run of consecutive trips that starts
and ends at the same location).

Requires each trip's ``origin_staypoint_id``/``destination_staypoint_id`` to
resolve to a ``location_id`` via an already-clustered `Staypoints` table
(see `Staypoints.generate_user_locations`). Narwhals performs the joins; the
stateful per-user tour scan runs in the Rust hierarchy kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw

from fastmob._core import tours_from_trips
from fastmob.constants import NULL_I64
from fastmob.utils._common import (
    _as_arrow,
    _drop_null_datetimes,
    _list_column_from_offsets,
    _narwhals_safe_value,
    _require_columns,
    _values_to_list,
)

from ._hierarchy_common import _UID_CODE_COL, _uid_labels_by_code, _with_interval_datetimes, _with_uid_codes
from .base import BaseDataFrame

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from .staypoints_dataframe import Staypoints
    from .trips_dataframe import Trips

_REQUIRED_COLUMNS = ["tour_id", "started_at", "finished_at"]


class Tours(BaseDataFrame):
    """One row per tour (a sequence of trips returning to its starting location).

    ``.df`` columns: ``tour_id``, ``started_at``, ``finished_at``,
    ``location_id`` (the anchor location the tour starts and ends at),
    ``journey`` (list of the trip ids making up the tour), plus ``uid_col``
    when present.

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
    >>> from fastmob.core import Tours
    >>> tours = Tours(pd.DataFrame({
    ...     "tour_id": [0],
    ...     "started_at": pd.to_datetime(["2020-01-01 08:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 18:00"]),
    ...     "location_id": [3],
    ...     "journey": [[0, 1]],
    ... }))
    >>> len(tours), tours["journey"].tolist()
    (1, [[0, 1]])
    """

    def __init__(self, df: IntoDataFrame, uid_col: str | None = None, validate: bool = True) -> None:
        super().__init__(df)
        self.uid_col = uid_col
        if validate:
            _require_columns(nw.from_native(df, eager_only=True), _REQUIRED_COLUMNS, "Tours")

    @staticmethod
    def from_trips(trips: Trips, staypoints_with_location: Staypoints) -> Tours:
        """Group consecutive trips into tours.

        1. Look up the location of each trip's origin and destination staypoint.
        2. Order the trips by user and start time.
        3. Scan each user's trips in Rust: a tour starts at a trip with a known origin location and ends at the first
           trip from there on that arrives at that location. The search resumes after it, so tours never overlap.
        4. Build one row per tour.

        Parameters
        ----------
        trips : Trips
            Trip summaries to scan.
        staypoints_with_location : Staypoints
            Staypoints carrying ``staypoint_id`` and ``location_id`` columns, see
            `Staypoints.generate_user_locations`.

        Returns
        -------
        Tours
            Round trips with their anchor location and the trip ids of each journey.

        Raises
        ------
        ValueError
            If staypoint location assignments are unavailable.

        Examples
        --------
        >>> tours = Tours.from_trips(trips, staypoints_with_location)  # doctest: +SKIP
        """
        sp_nw = nw.from_native(staypoints_with_location.df, eager_only=True)
        if "location_id" not in sp_nw.columns:
            raise ValueError(
                "Tours.from_trips requires staypoints_with_location to have a 'location_id' column; "
                "run Staypoints.generate_user_locations() first"
            )
        if "staypoint_id" not in sp_nw.columns:
            raise ValueError("Tours.from_trips requires staypoints_with_location to have a 'staypoint_id' column")

        uid_col = trips.uid_col
        group_key = uid_col if uid_col else "__uid__"

        tl_nw = _drop_null_datetimes(nw.from_native(trips.df, eager_only=True), "started_at")
        if not uid_col:
            tl_nw = tl_nw.with_columns(nw.lit(0, dtype=nw.Int64).alias(group_key))

        tl_nw = _with_endpoint_locations(tl_nw, sp_nw)
        tl_nw = tl_nw.sort([group_key, "started_at"]).with_columns(
            nw.col("trip_id").cast(nw.Int64),
            nw.col("started_at").cast(nw.Datetime("us")).dt.timestamp("us").cast(nw.Int64).alias("__started_at_us__"),
            nw.col("finished_at").cast(nw.Datetime("us")).dt.timestamp("us").cast(nw.Int64).alias("__finished_at_us__"),
            nw.col("__origin_location_id__").fill_null(NULL_I64).cast(nw.Int64),
            nw.col("__destination_location_id__").fill_null(NULL_I64).cast(nw.Int64),
        )
        tl_nw = _with_uid_codes(tl_nw, uid_col)
        code_to_uid = _uid_labels_by_code(tl_nw, group_key) if uid_col else {}

        (
            out_uid_codes,
            out_started_at_us,
            out_finished_at_us,
            out_location_id,
            journey_offsets,
            flat_journey,
        ) = tours_from_trips(
            _as_arrow(tl_nw.get_column(_UID_CODE_COL)),
            _as_arrow(tl_nw.get_column("trip_id")),
            _as_arrow(tl_nw.get_column("__started_at_us__")),
            _as_arrow(tl_nw.get_column("__finished_at_us__")),
            _as_arrow(tl_nw.get_column("__origin_location_id__")),
            _as_arrow(tl_nw.get_column("__destination_location_id__")),
        )

        uid_codes_list = _values_to_list(out_uid_codes)
        out_dict: dict[str, Any] = {
            "tour_id": list(range(len(uid_codes_list))),
            "__started_at_us__": _narwhals_safe_value(_as_arrow(out_started_at_us)),
            "__finished_at_us__": _narwhals_safe_value(_as_arrow(out_finished_at_us)),
            "location_id": _narwhals_safe_value(_as_arrow(out_location_id)),
            "journey": _list_column_from_offsets(flat_journey, journey_offsets),
        }
        if uid_col:
            out_dict[uid_col] = [code_to_uid[code] for code in uid_codes_list]

        out = _with_interval_datetimes(nw.from_dict(out_dict, backend=tl_nw.implementation))
        column_order = ([uid_col] if uid_col else []) + [
            "tour_id",
            "started_at",
            "finished_at",
            "location_id",
            "journey",
        ]
        return Tours(out.select(column_order).to_native(), uid_col=uid_col)


def _with_endpoint_locations(trips_nw: nw.DataFrame, staypoints_nw: nw.DataFrame) -> nw.DataFrame:
    """Add ``__origin_location_id__``/``__destination_location_id__`` from each trip's two staypoints.

    Staypoint ids are joined with missing ones filled by ``NULL_I64``, so both sides have an ``int64`` key.
    """
    sp_lookup = staypoints_nw.select(
        nw.col("staypoint_id").cast(nw.Int64),
        nw.col("location_id").cast(nw.Int64),
    )
    origin_lookup = sp_lookup.rename(
        {"staypoint_id": "__origin_staypoint_key__", "location_id": "__origin_location_id__"}
    )
    destination_lookup = sp_lookup.rename(
        {"staypoint_id": "__destination_staypoint_key__", "location_id": "__destination_location_id__"}
    )
    trips_nw = trips_nw.with_columns(
        nw.col("origin_staypoint_id").fill_null(NULL_I64).cast(nw.Int64).alias("__origin_staypoint_key__"),
        nw.col("destination_staypoint_id").fill_null(NULL_I64).cast(nw.Int64).alias("__destination_staypoint_key__"),
    )
    trips_nw = trips_nw.join(origin_lookup, on="__origin_staypoint_key__", how="left")
    return trips_nw.join(destination_lookup, on="__destination_staypoint_key__", how="left")
