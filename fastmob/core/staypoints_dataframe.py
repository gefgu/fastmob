"""Staypoints — validated, chronologically-bounded stop-location dataframe.

The second level of the Positionfixes -> Staypoints -> Triplegs -> Trips ->
Tours hierarchy (see `Positionfixes`). Built by
`Positionfixes.generate_staypoints`, which wraps the
`fastmob.preprocessing.stay_locations` detector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw
import pyarrow as pa

from fastmob._core import h3_to_latlng_arrow, latlng_to_h3_arrow
from fastmob.constants import LAT_CANDIDATES, LNG_CANDIDATES, TIMESTAMP_CANDIDATES, USER_ID_CANDIDATES
from fastmob.utils._common import (
    _as_arrow,
    _detect_required_column,
    _from_native,
    _own_data,
    _parsed_datetimes,
    _pick_existing_column,
    _plain_ids,
    _restore_ids,
    _uint64_series,
)

from ._hierarchy_common import STARTED_AT_CANDIDATES, _detect_interval_columns
from .base import BaseDataFrame

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

    from .locations_dataframe import Locations


class Staypoints(BaseDataFrame):
    """One row per detected stop: a place a user stayed for a while.

    Parameters
    ----------
    df : dataframe
        Source data; any Narwhals-compatible eager backend.
    uid_col : str, optional
        User-ID column; auto-detected when None.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    started_at_col : str, optional
        Arrival-time column; auto-detected when None.
    finished_at_col : str, optional
        Leaving-time column; auto-detected when None.
    parameters : dict, optional
        Stop-detection settings that produced the table, reused by `Positionfixes.generate_triplegs`.
    validate : bool, optional
        When True (default), check that required columns are present and
        that ``finished_at >= started_at`` for every row.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.core import Staypoints
    >>> stops = Staypoints(pd.DataFrame({
    ...     "user_id": ["ann", "ann"],
    ...     "lat": [45.0, 45.1],
    ...     "lng": [7.0, 7.4],
    ...     "started_at": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 09:00"]),
    ...     "finished_at": pd.to_datetime(["2020-01-01 08:05", "2020-01-01 10:00"]),
    ... }))
    >>> stops.uid_col, stops.create_activity_flag()["activity"].tolist()
    ('user_id', [False, True])
    """

    def __init__(
        self,
        df: IntoDataFrame,
        uid_col: str | None = None,
        lat_col: str | None = None,
        lng_col: str | None = None,
        started_at_col: str | None = None,
        finished_at_col: str | None = None,
        parameters: dict[str, Any] | None = None,
        validate: bool = True,
    ) -> None:
        super().__init__(df)
        nw_df = _from_native(df)
        columns = nw_df.columns

        if lat_col is None:
            lat_col = _pick_existing_column(columns, LAT_CANDIDATES)
        if lng_col is None:
            lng_col = _pick_existing_column(columns, LNG_CANDIDATES)
        uid_col, started_at_col, finished_at_col = _detect_interval_columns(
            columns, uid_col, started_at_col, finished_at_col
        )

        self.uid_col = uid_col
        self.lat_col = lat_col
        self.lng_col = lng_col
        self.started_at_col = started_at_col
        self.finished_at_col = finished_at_col
        self.parameters = {} if parameters is None else dict(parameters)

        if validate:
            self.validate(nw_df, started_at_col, finished_at_col)

    @classmethod
    def coerce(cls, value: IntoDataFrame | Staypoints, **column_overrides: Any) -> Staypoints:
        """Return a validated Staypoints wrapper for ``value``.

        Existing instances are returned unchanged. Raw dataframe-like inputs
        are constructed with the same column detection and validation as
        `Staypoints`, so measures can share one explicit boundary for
        accepting raw staypoint data.

        Parameters
        ----------
        value : Staypoints or dataframe
            Existing wrapper or raw interval table.
        **column_overrides
            Explicit column names, accepted only for a raw table.

        Returns
        -------
        Staypoints
            A validated wrapper.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob import Staypoints
        >>> raw = pd.DataFrame({"started_at": [pd.Timestamp("2024-01-01")],
        ...                     "finished_at": [pd.Timestamp("2024-01-01 01:00")]})
        >>> Staypoints.coerce(raw).started_at_col
        'started_at'
        """
        if isinstance(value, cls):
            if column_overrides:
                raise ValueError("column overrides are only valid when coercing a raw dataframe")
            return value
        return cls(value, **column_overrides)

    @staticmethod
    def validate(df: IntoDataFrame | nw.DataFrame, started_at_col: str, finished_at_col: str | None = None) -> None:
        """Check required interval columns and chronological ordering.

        Parameters
        ----------
        df : dataframe
            Staypoint interval table.
        started_at_col : str
            Start-time column.
        finished_at_col : str or None, optional
            End-time column to validate.

        Raises
        ------
        ValueError
            If a required column is missing or an interval ends before it starts.

        Examples
        --------
        >>> import pandas as pd
        >>> from fastmob import Staypoints
        >>> frame = pd.DataFrame({"started_at": [pd.Timestamp("2024-01-01")],
        ...                       "finished_at": [pd.Timestamp("2024-01-01 01:00")]})
        >>> Staypoints.validate(frame, "started_at", "finished_at")
        """
        nw_df = _from_native(df) if not isinstance(df, nw.DataFrame) else df
        columns = [started_at_col] if finished_at_col is None else [started_at_col, finished_at_col]
        for col in columns:
            if col not in nw_df.columns:
                raise ValueError(f"Staypoints requires a '{col}' column")
        if finished_at_col is None or len(nw_df) == 0:
            return
        # Parsed, because one column can be a datetime while the other is still a string.
        intervals = _parsed_datetimes(nw_df.select(columns), *columns)
        bad_rows = intervals.filter(nw.col(finished_at_col) < nw.col(started_at_col))
        if len(bad_rows) > 0:
            raise ValueError(
                f"Staypoints requires finished_at >= started_at for every row ({len(bad_rows)} violating row(s))"
            )

    @staticmethod
    def resolve_dataframe(
        staypoints: IntoDataFrame | Staypoints,
        user_id_col: str | None = None,
        timestamp_col: str | None = None,
        lat_col: str | None = None,
        lng_col: str | None = None,
        require_coordinates: bool = False,
    ) -> tuple[nw.DataFrame, str, str, str | None, str | None]:
        """Normalize staypoint input, resolve measure columns, and validate starts.

        1. For a `Staypoints`, take the column names it holds as defaults.
        2. Detect the remaining user, start-time and, with ``require_coordinates``, coordinate columns.
        3. Check that the start-time column exists.

        Raw dataframes need no end column, unlike the `Staypoints` constructor.

        Parameters
        ----------
        staypoints : dataframe or Staypoints
            Staypoints to read.
        user_id_col : str, optional
            User-ID column.
        timestamp_col : str, optional
            Start-time column.
        lat_col : str, optional
            Latitude column.
        lng_col : str, optional
            Longitude column.
        require_coordinates : bool, optional
            Whether the measure needs latitude and longitude.

        Returns
        -------
        df : narwhals.DataFrame
            The staypoints.
        user_id_col : str
            User-ID column.
        timestamp_col : str
            Start-time column.
        lat_col : str or None
            Latitude column.
        lng_col : str or None
            Longitude column.

        Examples
        --------
        >>> frame, uid, started_at, lat, lng = Staypoints.resolve_dataframe(staypoints)  # doctest: +SKIP
        """
        if isinstance(staypoints, Staypoints):
            user_id_col = user_id_col or staypoints.uid_col
            timestamp_col = timestamp_col or staypoints.started_at_col
            lat_col = lat_col or staypoints.lat_col
            lng_col = lng_col or staypoints.lng_col
            staypoints = staypoints.df

        df = _from_native(staypoints)
        user_id_col = _detect_required_column(df, user_id_col, USER_ID_CANDIDATES)
        # ``started_at`` is what a `Staypoints` calls it; the others are the names of visit tables.
        timestamp_col = _detect_required_column(df, timestamp_col, TIMESTAMP_CANDIDATES + STARTED_AT_CANDIDATES)
        if require_coordinates:
            lat_col = _detect_required_column(df, lat_col, LAT_CANDIDATES)
            lng_col = _detect_required_column(df, lng_col, LNG_CANDIDATES)
        Staypoints.validate(df, timestamp_col)
        return df, user_id_col, timestamp_col, lat_col, lng_col

    def create_activity_flag(self, method: str = "time_threshold", time_threshold_min: float = 15.0) -> Staypoints:
        """Flag each staypoint as a genuine "activity" by dwell time.

        See `fastmob.preprocessing.create_activity_flag`.

        Parameters
        ----------
        method : str, optional
            Activity-classification method. Default is ``"time_threshold"``.
        time_threshold_min : float, optional
            Minimum dwell duration in minutes. Default is 15.

        Returns
        -------
        Staypoints
            Copy with a boolean ``activity`` column.

        Examples
        --------
        >>> active = staypoints.create_activity_flag(time_threshold_min=20)  # doctest: +SKIP
        """
        from ..preprocessing import create_activity_flag

        return create_activity_flag(self, method=method, time_threshold_min=time_threshold_min)

    def generate_user_locations(
        self,
        epsilon_km: float = 0.1,
        min_samples: int = 1,
    ) -> tuple[Locations, Staypoints]:
        """Cluster each user's staypoints into recurring locations.

        1. Cluster the coordinates with `fastmob.preprocessing.cluster` (adjacent H3 cells, per user).
        2. Store the cluster number as ``location_id``, null for noise.
        3. Describe each location by the mean coordinates and count of its staypoints.

        Parameters
        ----------
        epsilon_km : float, optional
            Approximate spatial scale, in km, used to select an H3 grid
            resolution. Default ``0.1``.
        min_samples : int, optional
            Minimum staypoints in an H3 cell for it to be active. Default
            ``1``.

        Returns
        -------
        tuple[Locations, Staypoints]
            The detected locations, and a copy of ``self`` with a new
            ``location_id`` column (null where a staypoint didn't join any
            recurring location).

        Examples
        --------
        >>> locations, assigned = staypoints.generate_user_locations(epsilon_km=0.1)  # doctest: +SKIP
        """
        from ..preprocessing import cluster
        from .locations_dataframe import Locations

        clustered = cluster(
            self.df,
            cluster_radius_km=epsilon_km,
            min_samples=min_samples,
            datetime_col=self.started_at_col,
            lat_col=self.lat_col,
            lng_col=self.lng_col,
            uid_col=self.uid_col,
        )
        nwc = _from_native(clustered)
        nwc = nwc.with_columns(
            nw.when(nw.col("cluster") >= 0).then(nw.col("cluster")).otherwise(None).alias("location_id")
        ).drop("cluster")

        group_cols = [self.uid_col, "location_id"] if self.uid_col else ["location_id"]
        located = _plain_ids(nwc.filter(~nw.col("location_id").is_null()), self.uid_col)
        locations_df = located.group_by(group_cols).agg(
            nw.col(self.lat_col).mean().alias("center_lat"),
            nw.col(self.lng_col).mean().alias("center_lng"),
            nw.len().alias("n_staypoints"),
        )

        staypoints_with_location = self._with_frame(nwc.to_native())
        catalogue = _restore_ids(locations_df.to_native(), nwc, self.uid_col)
        locations = Locations(catalogue, uid_col=self.uid_col, scope="user", scheme="cluster")
        return locations, staypoints_with_location

    def generate_global_locations(self, h3_resolution: int = 9) -> tuple[Locations, Staypoints]:
        """Assign staypoints to shared H3 locations and return their catalogue.

        The returned ``Locations`` has global scope and one row per occupied
        H3 cell; the returned staypoints carry that cell as ``location_id``.

        Parameters
        ----------
        h3_resolution : int, optional
            H3 resolution from 0 through 15. Default is 9.

        Returns
        -------
        tuple[Locations, Staypoints]
            Shared H3 catalogue and its assigned staypoints.

        Examples
        --------
        >>> locations, assigned = staypoints.generate_global_locations(h3_resolution=9)  # doctest: +SKIP
        """
        if isinstance(h3_resolution, bool) or not isinstance(h3_resolution, int) or not 0 <= h3_resolution <= 15:
            raise ValueError("h3_resolution must be an integer between 0 and 15")
        from .locations_dataframe import Locations

        nwc = _from_native(self.df)
        cells = latlng_to_h3_arrow(
            _as_arrow(nwc.get_column(self.lat_col)), _as_arrow(nwc.get_column(self.lng_col)), h3_resolution
        )
        center_lats, center_lngs = h3_to_latlng_arrow(cells)
        arrow = nw.from_arrow(
            pa.table({"__center_lat__": center_lats, "__center_lng__": center_lngs}), backend=nwc.implementation
        )
        assigned = nwc.with_columns(
            _uint64_series(nwc, "location_id", _as_arrow(cells)),
            arrow.get_column("__center_lat__").alias("__center_lat__"),
            arrow.get_column("__center_lng__").alias("__center_lng__"),
        )
        locations_df = (
            assigned.drop_nulls(subset=["location_id"])
            .group_by("location_id")
            .agg(
                nw.col("__center_lat__").first().alias("center_lat"),
                nw.col("__center_lng__").first().alias("center_lng"),
                nw.len().alias("n_staypoints"),
            )
        )
        assigned = assigned.drop("__center_lat__", "__center_lng__")
        locations = Locations(locations_df.to_native(), scope="global", scheme="h3")
        return locations, self._with_frame(assigned.to_native())

    def associate_global_locations(self, locations: Locations, location_id_col: str = "location_id") -> Staypoints:
        """Validate preassigned exact global IDs against a location catalogue.

        Parameters
        ----------
        locations : Locations
            Global catalogue containing every permitted location ID.
        location_id_col : str, optional
            Assignment column in this table. Default is ``"location_id"``.

        Returns
        -------
        Staypoints
            Copy whose assignment column is named ``location_id``.

        Raises
        ------
        ValueError
            If the catalogue is not global or an assigned ID is unknown.

        Examples
        --------
        >>> assigned = staypoints.associate_global_locations(global_locations)  # doctest: +SKIP
        """
        if locations.scope != "global":
            raise ValueError("associate_global_locations requires global Locations")
        df = _from_native(self.df)
        if location_id_col not in df.columns:
            raise ValueError(f"Staypoints is missing global location-ID column {location_id_col!r}")
        known = set(_from_native(locations.df).get_column(locations.location_id_col).to_list())
        # `.unique()` first: boxing every row into a Python object costs ~10 s at 100M rows of mostly repeated ids.
        assigned = set(df.get_column(location_id_col).drop_nulls().unique().to_list())
        unknown = assigned - known
        if unknown:
            raise ValueError("Staypoints contains location IDs absent from the global Locations catalogue")
        if location_id_col != "location_id":
            df = df.rename({location_id_col: "location_id"})
        return self._with_frame(_own_data(df.to_native()))

    def _with_frame(self, df: IntoDataFrame) -> Staypoints:
        """Return a `Staypoints` over ``df`` with this object's column names and parameters."""
        return Staypoints(
            df,
            uid_col=self.uid_col,
            lat_col=self.lat_col,
            lng_col=self.lng_col,
            started_at_col=self.started_at_col,
            finished_at_col=self.finished_at_col,
            parameters=self.parameters,
        )

    def build_stvd(self, locations: Locations, **kwargs: Any) -> IntoDataFrame:
        """Aggregate these staypoints against a global Locations catalogue into an STVD frame.

        See `fastmob.measures.collective.build_stvd`.

        Parameters
        ----------
        locations : Locations
            Global location catalogue.
        **kwargs
            Forwarded to `fastmob.measures.collective.build_stvd`.

        Returns
        -------
        DataFrame
            Spatio-temporal visitation distribution.

        Examples
        --------
        >>> stvd = assigned_staypoints.build_stvd(global_locations)  # doctest: +SKIP
        """
        from ..measures.collective.stvd import build_stvd as _build_stvd

        return _build_stvd(self, locations, **kwargs)

    def interest_network(self, locations: Locations) -> IntoDataFrame:
        """Return the collective interest network over global ``locations``.

        See `fastmob.measures.collective.interest_network`.

        Parameters
        ----------
        locations : Locations
            Global location catalogue.

        Returns
        -------
        DataFrame
            Weighted interest-network edge list.

        Examples
        --------
        >>> network = assigned_staypoints.interest_network(global_locations)  # doctest: +SKIP
        """
        from ..measures.collective.interest_network import interest_network

        return interest_network(self, locations)

    def generate_daily_motifs(self, locations: Locations, *, carry_over_previous_night: bool = False) -> IntoDataFrame:
        """Compute one home-anchored mobility motif per user and day.

        See `fastmob.measures.individual.motifs.daily_motifs_from_staypoints`.

        Parameters
        ----------
        locations : Locations
            Global catalogue with home-location labels available to the motif method.
        carry_over_previous_night : bool, optional
            Start a day where the previous night was spent, instead of at home. Default False.

        Returns
        -------
        DataFrame
            One motif result per user and day.

        Examples
        --------
        >>> motifs = assigned_staypoints.generate_daily_motifs(global_locations)  # doctest: +SKIP
        """
        from ..measures.individual.motifs import daily_motifs_from_staypoints

        return daily_motifs_from_staypoints(self, locations, carry_over_previous_night=carry_over_previous_night)
