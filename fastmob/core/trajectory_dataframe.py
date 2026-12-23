"""TrajDataFrame — Narwhals-backed trajectory wrapper.

The measure, preprocessing and trajectory methods pass the resolved column names to the function of the same name in
`fastmob.measures`, `fastmob.preprocessing` or `fastmob.trajectory`; the logic lives there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob.constants import DATETIME, DEFAULT_CRS, TILE_ID, UID
from fastmob.core.base import (
    BaseDataFrame,
    _rename_native_columns,
    _require_rename_sources,
    _rows_to_table,
)
from fastmob.measures.individual import jump_lengths
from fastmob.utils._common import _detect_trajectory_columns, _prepare_trajectory, _strip_time_zone

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    import geopandas as gpd
    from narwhals.typing import IntoDataFrame

    from fastmob.core.flow_dataframe import FlowDataFrame

LATITUDE = "lat"
LONGITUDE = "lng"
TID = "tid"
_DEFAULT_CRS_ATTR = {"init": DEFAULT_CRS.lower()}


class _ColumnNames(TypedDict):
    """The column keyword arguments every measure and preprocessing function takes."""

    datetime_col: str | None
    lat_col: str | None
    lng_col: str | None
    uid_col: str | None


def _nearest_tessellation_values(origin: gpd.GeoDataFrame, tessellation: gpd.GeoDataFrame, column: str) -> Any:
    """Return ``column`` of the nearest tessellation point (squared distance in degrees) for each ``origin`` row."""

    def nearest_index(row: Any) -> Any:
        point = row.geometry
        distances = tessellation.geometry.apply(
            lambda candidate: (point.y - candidate.y) ** 2 + (point.x - candidate.x) ** 2
        )
        return distances.idxmin()

    indices = origin.apply(nearest_index, axis=1)
    return tessellation.loc[indices, column]


class TrajDataFrame(BaseDataFrame):
    """Narwhals-backed wrapper for trajectory data.

    Accepts any eager DataFrame backend (pandas, polars, …) and exposes a
    unified mobility-analysis API.

    Construction:

    1. ``dict``, ``list`` and ``numpy.ndarray`` input becomes a ``pyarrow.Table``.
    2. The columns named by ``latitude``, ``longitude``, ``datetime``, ``user_id`` and ``trajectory_id`` are renamed
       to ``lat``, ``lng``, ``datetime``, ``uid`` and ``tid``.
    3. The column names are resolved, from ``*_col`` or a priority list.
    4. With ``timestamp``, a non-datetime datetime column is parsed.
    5. With ``sort``, the rows are cleaned and sorted.

    Another ``TrajDataFrame`` is wrapped with its data and settings, and the other arguments are ignored.

    Parameters
    ----------
    df : dataframe
        Source data.  Accepted types: ``pandas.DataFrame``, ``polars.DataFrame``,
        any Narwhals-compatible eager frame, plain ``list``, ``numpy.ndarray``, or
        ``dict``.
    sort : bool, optional
        If ``True``, sort the data by ``(uid, datetime)`` on construction, which also drops rows with a null datetime,
        latitude or longitude. Default ``False``.
    timestamp : bool, optional
        If ``True``, parse a string datetime column (as UTC for Polars input). Default ``False``.
    datetime_col : str, optional
        Name of the datetime column in *df* (overrides auto-detection).
    lat_col : str, optional
        Name of the latitude column (overrides auto-detection).
    lng_col : str, optional
        Name of the longitude column (overrides auto-detection).
    uid_col : str, optional
        Name of the user-ID column (overrides auto-detection).
    latitude : str, optional
        Source column to rename to ``'lat'``.
    longitude : str, optional
        Source column to rename to ``'lng'``.
    datetime : str, optional
        Source column to rename to ``'datetime'``.
    user_id : str, optional
        Source column to rename to ``'uid'``.
    trajectory_id : str, optional
        Source column to rename to ``'tid'``.
    crs : dict, optional
        Coordinate reference system. Default ``{"init": "epsg:4326"}``.
    parameters : dict, optional
        Arbitrary metadata dictionary. Default ``{}``.
    **kwargs
        Ignored.

    Raises
    ------
    ValueError
        If a column or row position to rename is not in the data.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> data = [
    ...     [1, 39.984094, 116.319236, "2008-10-23 13:53:05"],
    ...     [1, 39.984198, 116.319322, "2008-10-23 13:53:06"],
    ...     [1, 39.984224, 116.319402, "2008-10-23 13:53:11"],
    ... ]
    >>> df = pd.DataFrame(data, columns=["uid", "lat", "lng", "datetime"])
    >>> tdf = fastmob.TrajDataFrame(df)
    >>> tdf.uid_col
    'uid'
    """

    def __init__(
        self,
        df: IntoDataFrame | TrajDataFrame | dict[str, Any] | list[Any] | np.ndarray,
        sort: bool = False,
        timestamp: bool = False,
        datetime_col: str | None = None,
        lat_col: str | None = None,
        lng_col: str | None = None,
        uid_col: str | None = None,
        latitude: str | int | None = None,
        longitude: str | int | None = None,
        datetime: str | int | None = None,
        user_id: str | int | None = None,
        trajectory_id: str | int | None = None,
        crs: dict[str, str] | None = None,
        parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(df, TrajDataFrame):
            super().__init__(df.df)
            self.sorted = df.sorted
            self.datetime_col = df.datetime_col
            self.lat_col = df.lat_col
            self.lng_col = df.lng_col
            self.uid_col = df.uid_col
            self.trajectory_id_col = getattr(df, "trajectory_id_col", TID)
            self.crs = getattr(df, "crs", _DEFAULT_CRS_ATTR)
            self.parameters = getattr(df, "parameters", {})
            self._info = getattr(df, "_info", None)
            return

        latitude = LATITUDE if latitude is None else latitude
        longitude = LONGITUDE if longitude is None else longitude
        datetime = DATETIME if datetime is None else datetime
        user_id = UID if user_id is None else user_id
        trajectory_id = TID if trajectory_id is None else trajectory_id
        self.crs = _DEFAULT_CRS_ATTR if crs is None else crs
        self.parameters = {} if parameters is None else parameters
        self._info = None

        # Called even with nothing to rename: it also turns dict/list/ndarray input into a table.
        df = self._rename_columns(
            df,
            {
                latitude: LATITUDE,
                longitude: LONGITUDE,
                datetime: DATETIME,
                user_id: UID,
                trajectory_id: TID,
            },
        )

        super().__init__(df)

        self.sorted = False
        # Through Narwhals: a pyarrow.Table's own `.columns` holds arrays, not names.
        nw_columns = nw.from_native(self.df, eager_only=True).columns
        datetime_col = DATETIME if datetime_col is None and DATETIME in nw_columns else datetime_col
        lat_col = LATITUDE if lat_col is None and LATITUDE in nw_columns else lat_col
        lng_col = LONGITUDE if lng_col is None and LONGITUDE in nw_columns else lng_col
        uid_col = UID if uid_col is None and UID in nw_columns else uid_col
        self.trajectory_id_col = TID if TID in nw_columns else None
        self.datetime_col, self.lat_col, self.lng_col, self.uid_col = _detect_trajectory_columns(
            nw.from_native(self.df, eager_only=True), datetime_col, lat_col, lng_col, uid_col
        )

        if timestamp and self.datetime_col is not None:
            nw_df = nw.from_native(self.df)
            col_dtype = nw_df.schema[self.datetime_col]
            if not isinstance(col_dtype, nw.Datetime):
                if "polars" in str(type(self.df)).lower():
                    import polars as pl

                    native_pl_df = nw_df.to_native()
                    self.df = native_pl_df.with_columns(pl.col(self.datetime_col).str.to_datetime(time_zone="UTC"))
                else:
                    self.df = nw_df.with_columns(nw.col(self.datetime_col).str.to_datetime()).to_native()

        if sort:
            nw_df = nw.from_native(self.df, eager_only=True)
            sorted_df, *_ = _prepare_trajectory(
                nw_df,
                datetime_col=self.datetime_col,
                lat_col=self.lat_col,
                lng_col=self.lng_col,
                uid_col=self.uid_col,
            )
            self.df = sorted_df.to_native()
            self.sorted = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rename_columns(
        df: IntoDataFrame | dict[str, Any] | list[Any] | np.ndarray, mapping: dict[str | int, str]
    ) -> IntoDataFrame:
        """Rename source columns to fastmob's names, turning dict and row-major input into a pyarrow.Table.

        1. A dict or a non-empty list/array always becomes a table, even with nothing to rename, because Narwhals
           cannot wrap them. Rows are matched to names by position, so ``mapping`` keys are positions there.
        2. Any other dataframe is renamed through Narwhals, and returned unchanged if that fails.

        Parameters
        ----------
        df : dataframe, dict, list or numpy.ndarray
            Data to wrap.
        mapping : dict
            ``{source column or position: new name}``.

        Returns
        -------
        dataframe
            A native eager dataframe.

        Examples
        --------
        >>> TrajDataFrame._rename_columns([[1.0, 2.0]], {0: "lat", 1: "lng"}).column_names
        ['lat', 'lng']
        """
        mapping = {source: target for source, target in mapping.items() if source != target}
        if isinstance(df, dict):
            table = pa.table(df)
            _require_rename_sources(mapping, table.column_names)
            return table.rename_columns(mapping) if mapping else table
        if isinstance(df, (list, np.ndarray)) and len(df) > 0:
            _require_rename_sources(mapping, range(len(df[0])))
            return _rows_to_table(df, [str(mapping.get(idx, idx)) for idx in range(len(df[0]))])
        return _rename_native_columns(df, mapping)

    def _column_names(self) -> _ColumnNames:
        """The resolved column names, as keyword arguments for the functions the methods delegate to."""
        return {
            "datetime_col": self.datetime_col,
            "lat_col": self.lat_col,
            "lng_col": self.lng_col,
            "uid_col": self.uid_col,
        }

    # ------------------------------------------------------------------
    # Measure methods
    # ------------------------------------------------------------------

    def jump_lengths(self, merge: bool = False) -> IntoDataFrame | np.ndarray | pa.Array:
        """Compute the jump lengths (km) between consecutive GPS points.

        See `fastmob.measures.individual.jump_lengths`.

        Parameters
        ----------
        merge : bool, optional
            If ``True``, return the jump lengths of all users as one flat array.
            Default ``False``.

        Returns
        -------
        DataFrame or array
            A DataFrame with columns ``uid`` (when a user column is present)
            and ``jump_lengths`` containing a list of distances per user, or
            with ``merge=True`` a flat NumPy or Arrow array.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.jump_lengths()  # doctest: +SKIP
        """
        return jump_lengths(self.df, merge=merge, **self._column_names())

    def radius_of_gyration(self) -> IntoDataFrame:
        """Compute the radius of gyration (km) for each user.

        Returns
        -------
        DataFrame
            A DataFrame with columns ``uid`` (when present) and
            ``radius_of_gyration``.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.radius_of_gyration()  # doctest: +SKIP
        """
        from fastmob.measures.individual import radius_of_gyration

        return radius_of_gyration(self.df, **self._column_names())

    def work_location(self, **kwargs: Any) -> IntoDataFrame:
        """Infer the most-visited weekday daytime location for each user.

        Delegates to `fastmob.measures.individual.work_location` with
        this dataframe's column names.

        Parameters
        ----------
        **kwargs
            Forwarded to `fastmob.measures.individual.work_location`.

        Returns
        -------
        DataFrame
            Inferred weekday daytime location for each user.

        Examples
        --------
        >>> workplaces = tdf.work_location()  # doctest: +SKIP
        """
        from fastmob.measures.individual import work_location

        return work_location(self.df, **self._column_names(), **kwargs)

    def interpolate(
        self,
        method: str = "linear",
        sampling_rate_s: float = 3600.0,
        **method_kwargs: Any,
    ) -> TrajDataFrame:
        """Fill gaps in the trajectory using a named interpolation algorithm.

        Parameters
        ----------
        method : str, optional
            One of ``"linear"``, ``"cubic_spline"``, ``"kinematic"``, or
            ``"random_walk"``. Default ``"linear"``.
        sampling_rate_s : float, optional
            Maximum time gap, in seconds, allowed between consecutive points
            before a point is inserted (one per gap). Default ``3600.0``.
        **method_kwargs
            Method-specific parameters; see
            `fastmob.trajectory.interpolate`.

        Returns
        -------
        TrajDataFrame

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.to_datetime(
        ...         ["2020-01-01 00:00", "2020-01-01 02:00", "2020-01-01 03:00"]
        ...     ),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.interpolate(sampling_rate_s=3600.0)  # doctest: +SKIP
        """
        from fastmob.trajectory import interpolate as _interpolate

        result = _interpolate(
            self.df, method=method, sampling_rate_s=sampling_rate_s, **self._column_names(), **method_kwargs
        )
        return TrajDataFrame(result, **self._column_names())

    def smooth(self, method: str = "kalman_cv", **method_kwargs: Any) -> TrajDataFrame:
        """Smooth the trajectory's positions using a named algorithm.

        Unlike `interpolate`, row count and row order are unchanged --
        every point's ``(lat, lng)`` is replaced with a denoised estimate at
        its original timestamp.

        Parameters
        ----------
        method : str, optional
            Only ``"kalman_cv"`` is shipped currently. Default ``"kalman_cv"``.
        **method_kwargs
            Method-specific parameters; see
            `fastmob.trajectory.smooth`.

        Returns
        -------
        TrajDataFrame

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.smooth()  # doctest: +SKIP
        """
        from fastmob.trajectory import smooth as _smooth

        result = _smooth(self.df, method=method, **self._column_names(), **method_kwargs)
        return TrajDataFrame(result, **self._column_names())

    def interpolate_at(
        self,
        at: str | dt.datetime | np.datetime64 | Sequence[Any],
        method: str = "linear",
    ) -> IntoDataFrame:
        """Query the interpolated position of each user at one or more timestamps.

        Parameters
        ----------
        at : str, datetime, numpy.datetime64 or sequence of these
            A single timestamp-like, or a sequence of timestamp-likes.
        method : str, optional
            ``"linear"`` (default) or ``"nearest"``.

        Returns
        -------
        DataFrame
            One row per ``(uid, query_time)`` pair with ``lat``, ``lng``,
            and a ``valid`` column.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.to_datetime(
        ...         ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 02:00"]
        ...     ),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.interpolate_at("2020-01-01 00:30")  # doctest: +SKIP
        """
        from fastmob.trajectory import interpolate_at as _interpolate_at

        return _interpolate_at(self.df, at, method=method, **self._column_names())

    def trajectory_distance(
        self,
        other: IntoDataFrame | TrajDataFrame,
        method: str = "dtw",
        **method_kwargs: Any,
    ) -> float:
        """Compute a similarity/distance metric against another trajectory's point-sequence.

        Parameters
        ----------
        other : dataframe or TrajDataFrame
            Another trajectory (any Narwhals-compatible eager backend, or a
            ``TrajDataFrame``). Must represent a single user's point-sequence.
        method : str, optional
            One of ``"dtw"``, ``"frechet"``, ``"hausdorff"``, or ``"lcss"``.
            Default ``"dtw"``.
        **method_kwargs
            Method-specific parameters; see
            `fastmob.trajectory.trajectory_distance`.

        Returns
        -------
        float

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "lat": [0.0, 1.0, 2.0], "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.trajectory_distance(df, method="dtw")
        0.0
        """
        from fastmob.trajectory import trajectory_distance as _trajectory_distance

        return _trajectory_distance(self, other, method=method, **method_kwargs)

    # ------------------------------------------------------------------
    # Preprocessing methods
    # ------------------------------------------------------------------

    def compress(self, spatial_radius_km: float = 0.2, inplace: bool = False) -> TrajDataFrame:
        """Compress the trajectory by collapsing nearby consecutive points.

        Parameters
        ----------
        spatial_radius_km : float, optional
            Spatial radius (km) used to decide whether two consecutive points
            belong to the same stop. Default 0.2.
        inplace : bool, optional
            If ``True``, modify this object and return ``self``.
            If ``False`` (default), return a new ``TrajDataFrame``.

        Returns
        -------
        TrajDataFrame

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1],
        ...     "lat": [0.0, 0.0001, 1.0],
        ...     "lng": [0.0, 0.0001, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.compress()  # doctest: +SKIP
        """
        from fastmob.preprocessing import compress

        compressed_df = compress(self.df, spatial_radius_km=spatial_radius_km, **self._column_names())
        if inplace:
            self.df = compressed_df
            return self
        return TrajDataFrame(compressed_df, **self._column_names())

    def stay_locations(self, inplace: bool = False, **kwargs: Any) -> TrajDataFrame:
        """Detect stay locations (stops) in the trajectory.

        Parameters
        ----------
        inplace : bool, optional
            If ``True``, modify this object and return ``self``.
            If ``False`` (default), return a new ``TrajDataFrame``.
        **kwargs
            Extra keyword arguments forwarded to
            ``fastmob.preprocessing.stay_locations``.

        Returns
        -------
        TrajDataFrame
            A DataFrame whose rows are detected stops, with an extra
            ``leaving_datetime`` column.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1, 1, 1],
        ...     "lat": [0.0, 0.0001, 0.0, 1.0],
        ...     "lng": [0.0, 0.0, 0.0001, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=4, freq="30min"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.stay_locations(minutes_for_a_stop=20)  # doctest: +SKIP
        """
        from fastmob.preprocessing import stay_locations

        stay_df = stay_locations(self.df, **self._column_names(), **kwargs)
        if inplace:
            self.df = stay_df
            return self
        return TrajDataFrame(stay_df, **self._column_names())

    # ------------------------------------------------------------------
    # Conversion methods
    # ------------------------------------------------------------------

    def to_flowdataframe(self, tessellation: gpd.GeoDataFrame, self_loops: bool = True) -> FlowDataFrame:
        """Aggregate the trajectory into a FlowDataFrame using a tessellation.

        1. Order the points by user and time and find the tile of each one.
        2. Every pair of consecutive points of a user is one movement, from the tile of the first to the tile of the
           second. A movement with an end outside the tessellation is silently dropped.
        3. Count the movements of each ``(origin, destination)`` pair.

        Parameters
        ----------
        tessellation : geopandas.GeoDataFrame
            Spatial tessellation with a ``tile_id`` column and polygon geometries.
        self_loops : bool, optional
            If ``True`` (default), include movements that start and end in the
            same tile.

        Returns
        -------
        FlowDataFrame

        Notes
        -----
        Requires ``fastmob[geo]``::

            pip install "fastmob[geo]"

        Examples
        --------
        >>> import fastmob
        >>> tdf = fastmob.data.load_dataset("foursquare_nyc")  # doctest: +SKIP
        >>> from fastmob.tessellation.tilers import tiler  # doctest: +SKIP
        >>> tess = tiler.get("squared", base_shape="New York City", meters=2000)  # doctest: +SKIP
        >>> fdf = tdf.to_flowdataframe(tess)  # doctest: +SKIP
        """
        from fastmob.core import FlowDataFrame

        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError("geopandas is required for flow datasets: pip install fastmob[geo]") from exc

        frame = self.to_pandas()
        uid_col = self.uid_col
        if uid_col is None:
            uid_col = "__fastmob_user__"  # without a user column every point belongs to one user
            frame = frame.assign(**{uid_col: 0})
        frame = frame.sort_values([uid_col, self.datetime_col], kind="mergesort").reset_index(drop=True)
        points = gpd.GeoDataFrame(
            frame.copy(),
            geometry=gpd.points_from_xy(frame[self.lng_col], frame[self.lat_col]),
            crs=DEFAULT_CRS,
        )
        tess = tessellation
        if getattr(tess, "crs", None) is None:
            tess = tess.set_crs(DEFAULT_CRS)
        if points.crs != tess.crs:
            points = points.to_crs(tess.crs)

        joined = gpd.sjoin(points, tess[[TILE_ID, "geometry"]], how="left", predicate="within")
        joined["destination"] = joined[TILE_ID].shift(-1)
        joined["next_uid"] = joined[uid_col].shift(-1)
        flow = joined[joined[uid_col] == joined["next_uid"]].dropna(subset=[TILE_ID, "destination"])
        flow = flow.groupby([TILE_ID, "destination"], dropna=True).size().reset_index(name="flow")
        flow = flow.rename(columns={TILE_ID: "origin"})
        if not self_loops:
            flow = flow[flow["origin"] != flow["destination"]]
        return FlowDataFrame(flow, tessellation=tessellation)

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """Convert to a ``geopandas.GeoDataFrame`` with Point geometry.

        Returns
        -------
        geopandas.GeoDataFrame
            Same rows as the trajectory, with an additional ``geometry``
            column containing ``shapely.geometry.Point`` objects built from
            the latitude and longitude columns.

        Notes
        -----
        Requires ``fastmob[geo]``::

            pip install "fastmob[geo]"

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1],
        ...     "lat": [48.8566, 48.8578],
        ...     "lng": [2.3522, 2.3530],
        ...     "datetime": pd.date_range("2020-01-01", periods=2, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> gdf = tdf.to_geodataframe()  # doctest: +SKIP
        """
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError('geopandas is required: pip install "fastmob[geo]"') from exc

        native_df = self.to_pandas()
        return gpd.GeoDataFrame(
            native_df,
            geometry=gpd.points_from_xy(native_df[self.lng_col], native_df[self.lat_col]),
            crs=DEFAULT_CRS,
        )

    def mapping(self, tessellation: gpd.GeoDataFrame, remove_na: bool = False) -> TrajDataFrame:
        """Assign each trajectory point to a tile in a spatial tessellation.

        Adds a ``tile_id`` column to the result: the polygon containing the point, or, for a tessellation of points,
        the nearest one.

        Parameters
        ----------
        tessellation : geopandas.GeoDataFrame
            Spatial tessellation with Polygon or Point geometries and a
            ``tile_id`` column.
        remove_na : bool, optional
            If ``True``, remove points that fall outside the tessellation.
            Default ``False`` (keep them with ``NaN`` tile_id). Has no effect on a tessellation of points.

        Returns
        -------
        TrajDataFrame
            Original trajectory with an extra ``tile_id`` column.

        Notes
        -----
        Requires ``fastmob[geo]``::

            pip install "fastmob[geo]"

        Examples
        --------
        >>> import fastmob
        >>> tdf = fastmob.data.load_dataset("foursquare_nyc")  # doctest: +SKIP
        >>> from fastmob.tessellation.tilers import tiler  # doctest: +SKIP
        >>> tess = tiler.get("squared", base_shape="New York City", meters=2000)  # doctest: +SKIP
        >>> mapped = tdf.mapping(tess)  # doctest: +SKIP
        """
        try:
            import geopandas as gpd
            import pandas as pd
            from shapely.geometry import Point, Polygon
        except ImportError as exc:
            raise ImportError('geopandas and shapely are required: pip install "fastmob[geo]"') from exc

        gdf = self.to_geodataframe()

        tess = tessellation
        if getattr(tess, "crs", None) is None:
            tess = tess.set_crs(DEFAULT_CRS)
        if gdf.crs != tess.crs:
            gdf = gdf.to_crs(tess.crs)

        tile_id_col = TILE_ID
        if tile_id_col not in tess.columns:
            raise ValueError(f"Tessellation must have a '{tile_id_col}' column.")

        if all(isinstance(x, Polygon) for x in tess.geometry):
            how = "inner" if remove_na else "left"
            joined = gpd.sjoin(gdf, tess[[tile_id_col, "geometry"]], how=how, predicate="within")
            tile_ids = joined[[tile_id_col]]
        elif all(isinstance(x, Point) for x in tess.geometry):
            tile_series = _nearest_tessellation_values(gdf, tess, tile_id_col)
            tile_ids = pd.DataFrame({tile_id_col: tile_series.values}, index=tile_series.index)
        else:
            raise ValueError("Tessellation geometry must be all Polygon or all Point.")

        native_df = self.to_pandas()
        result_df = native_df.merge(tile_ids, left_index=True, right_index=True)
        return TrajDataFrame(result_df, **self._column_names(), crs=self.crs, parameters=self.parameters.copy())

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def sort_by_uid_and_datetime(self) -> TrajDataFrame:
        """Return a copy sorted by user ID then datetime.

        Returns
        -------
        TrajDataFrame
            New TrajDataFrame with rows sorted ascending by
            ``(uid, datetime)``.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [2, 1, 1],
        ...     "lat": [0.0, 1.0, 2.0],
        ...     "lng": [0.0, 0.0, 0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=3, freq="h"),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> sorted_tdf = tdf.sort_by_uid_and_datetime()
        """
        sort_cols = []
        if self.uid_col:
            sort_cols.append(self.uid_col)
        sort_cols.append(self.datetime_col)

        nw_df = nw.from_native(self.df, eager_only=True)
        sorted_df = nw_df.sort(sort_cols).to_native()

        result = TrajDataFrame(sorted_df, **self._column_names(), crs=self.crs, parameters=self.parameters.copy())
        result.sorted = True
        return result

    def settings_from(self, other: TrajDataFrame) -> None:
        """Copy metadata attributes from another TrajDataFrame.

        Parameters
        ----------
        other : TrajDataFrame
            Source TrajDataFrame to copy attributes from.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1], "lat": [0.0], "lng": [0.0],
        ...     "datetime": pd.date_range("2020-01-01", periods=1),
        ... })
        >>> tdf1 = fastmob.TrajDataFrame(df.copy())
        >>> tdf2 = fastmob.TrajDataFrame(df.copy(), parameters={"source": "gps"})
        >>> tdf1.settings_from(tdf2)
        >>> tdf1.parameters
        {'source': 'gps'}
        """
        self.crs = getattr(other, "crs", self.crs)
        self.parameters = dict(getattr(other, "parameters", self.parameters))
        self.sorted = getattr(other, "sorted", self.sorted)
        self.uid_col = getattr(other, "uid_col", self.uid_col)
        self.datetime_col = getattr(other, "datetime_col", self.datetime_col)
        self.lat_col = getattr(other, "lat_col", self.lat_col)
        self.lng_col = getattr(other, "lng_col", self.lng_col)
        self.trajectory_id_col = getattr(other, "trajectory_id_col", self.trajectory_id_col)

    def timezone_conversion(self, from_timezone: str, to_timezone: str) -> None:
        """Convert the datetime column from one timezone to another, in place.

        The result has timezone information stripped (tz-naive), matching the
        behaviour of the original scikit-mobility implementation.

        Parameters
        ----------
        from_timezone : str
            Current timezone of the datetime column, e.g. ``'GMT'``.
        to_timezone : str
            Target timezone, e.g. ``'Asia/Shanghai'``.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> df = pd.DataFrame({
        ...     "uid": [1, 1],
        ...     "lat": [39.984, 39.985],
        ...     "lng": [116.319, 116.320],
        ...     "datetime": pd.to_datetime(["2008-10-23 05:53:05", "2008-10-23 05:53:06"]),
        ... })
        >>> tdf = fastmob.TrajDataFrame(df)
        >>> tdf.timezone_conversion("GMT", "Asia/Shanghai")
        >>> tdf[tdf.datetime_col].iloc[0]  # doctest: +SKIP
        Timestamp('2008-10-23 13:53:05')
        """
        nw_df = nw.from_native(self.df, eager_only=True)
        converted = nw_df.with_columns(
            nw.col(self.datetime_col).dt.replace_time_zone(from_timezone).dt.convert_time_zone(to_timezone)
        )
        self.df = _strip_time_zone(converted, self.datetime_col).to_native()
