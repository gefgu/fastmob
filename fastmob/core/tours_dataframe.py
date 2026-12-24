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
import pyarrow.compute as pc

from fastmob._core import tours_from_trips
from fastmob.constants import NULL_I64
from fastmob.utils._common import (
    _arrow_series,
    _as_arrow,
    _as_naive_utc,
    _drop_null_datetimes,
    _from_native,
    _list_column_from_offsets,
    _narwhals_safe_value,
    _plain_ids,
    _require_columns,
    _restore_ids,
    _sort_keeping_ties,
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
            _require_columns(_from_native(df), _REQUIRED_COLUMNS, "Tours")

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
        sp_nw = _from_native(staypoints_with_location.df)
        if "location_id" not in sp_nw.columns:
            raise ValueError(
                "Tours.from_trips requires staypoints_with_location to have a 'location_id' column; "
                "run Staypoints.generate_user_locations() first"
            )
        if "staypoint_id" not in sp_nw.columns:
            raise ValueError("Tours.from_trips requires staypoints_with_location to have a 'staypoint_id' column")

        uid_col = trips.uid_col
        group_key = uid_col if uid_col else "__uid__"

        source = _drop_null_datetimes(_from_native(trips.df), "started_at")
        tl_nw = _plain_ids(source, uid_col)
        sp_nw = _plain_ids(sp_nw, uid_col)
        tl_nw = _as_naive_utc(tl_nw, "started_at", "finished_at")
        if not uid_col:
            tl_nw = tl_nw.with_columns(nw.lit(0, dtype=nw.Int64).alias(group_key))

        tl_nw = _with_endpoint_locations(tl_nw, sp_nw)
        tl_nw = _sort_keeping_ties(tl_nw, [group_key, "started_at"]).with_columns(
            nw.col("trip_id").cast(nw.Int64),
            nw.col("started_at").cast(nw.Datetime("us")).dt.timestamp("us").cast(nw.Int64).alias("__started_at_us__"),
            nw.col("finished_at").cast(nw.Datetime("us")).dt.timestamp("us").cast(nw.Int64).alias("__finished_at_us__"),
            _id_or_sentinel(tl_nw, "__origin_location_id__"),
            _id_or_sentinel(tl_nw, "__destination_location_id__"),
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
        return Tours(_restore_ids(out.select(column_order).to_native(), source, uid_col), uid_col=uid_col)


def _with_endpoint_locations(trips_nw: nw.DataFrame, staypoints_nw: nw.DataFrame) -> nw.DataFrame:
    """Add ``__origin_location_id__``/``__destination_location_id__`` from each trip's two staypoints.

    A missing staypoint or location is ``NULL_I64``. The lookup runs on Arrow arrays, because PyArrow cannot join a
    table that has list columns such as ``tripleg_ids``.
    """
    lookup = staypoints_nw.select(
        _id_or_sentinel(staypoints_nw, "staypoint_id"), _id_or_sentinel(staypoints_nw, "location_id")
    )
    staypoint_ids, location_ids = (_as_arrow(lookup.get_column(name)) for name in ("staypoint_id", "location_id"))
    columns = []
    for end in ("origin", "destination"):
        keys = _as_arrow(
            trips_nw.select(_id_or_sentinel(trips_nw, f"{end}_staypoint_id")).get_column(f"{end}_staypoint_id")
        )
        rows = pc.index_in(keys, value_set=staypoint_ids)
        locations = pc.fill_null(pc.take(location_ids, rows), NULL_I64)
        name = f"__{end}_location_id__"
        columns.append(_arrow_series(trips_nw, name, locations).alias(name))
    return trips_nw.with_columns(*columns)
