"""FlowDataFrame — Narwhals-backed origin-destination flow wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np
import pyarrow as pa

from fastmob.constants import DESTINATION, FLOW, ORIGIN, TILE_ID
from fastmob.core.base import BaseDataFrame, _rename_native_columns, _rows_to_table
from fastmob.utils._common import _from_native

if TYPE_CHECKING:
    import geopandas as gpd
    from narwhals.typing import IntoDataFrame
    from shapely.geometry.base import BaseGeometry

    from fastmob.core.locations_dataframe import Locations


class FlowDataFrame(BaseDataFrame):
    """Narwhals-backed wrapper for origin-destination flow data.

    Stores a flow table with columns ``origin``, ``destination``, and
    ``flow``, optionally coupled with a spatial tessellation
    (``geopandas.GeoDataFrame``).

    Parameters
    ----------
    df : dataframe, optional
        Source data.  Accepted types: ``pandas.DataFrame``,
        ``polars.DataFrame``, any Narwhals-compatible eager frame, ``list``,
        ``numpy.ndarray``, or ``dict``.
    origin : str, optional
        Column name for origin tile IDs. Default ``'origin'``.
    destination : str, optional
        Column name for destination tile IDs. Default ``'destination'``.
    flow : str, optional
        Column name for flow values. Default ``'flow'``.
    tile_id : str, optional
        Column name for tile IDs in the tessellation. Default ``'tile_id'``.
    tessellation : geopandas.GeoDataFrame, optional
        Spatial tessellation associated with the flow data.
    locations : Locations, optional
        Location catalogue of the origins and destinations; takes the place of ``tessellation``.
    parameters : dict, optional
        Arbitrary metadata dictionary. Default ``{}``.
    **kwargs
        Only ``columns`` is read: the column names of ``list`` or ``numpy.ndarray`` input (default ``"0"``, ``"1"``,
        ...).

    Raises
    ------
    ValueError
        If ``origin``, ``destination`` or ``flow`` names a column the data does not have.

    Examples
    --------
    >>> import pandas as pd
    >>> import fastmob
    >>> flows = pd.DataFrame({
    ...     "origin": ["A", "A", "B"],
    ...     "destination": ["A", "B", "A"],
    ...     "flow": [100, 50, 30],
    ... })
    >>> fdf = fastmob.FlowDataFrame(flows)
    >>> fdf.get_flow("A", "B")
    50
    """

    def __init__(
        self,
        df: IntoDataFrame | FlowDataFrame | dict[str, Any] | list[Any] | np.ndarray | None = None,
        origin: str = ORIGIN,
        destination: str = DESTINATION,
        flow: str = FLOW,
        tile_id: str = TILE_ID,
        tessellation: gpd.GeoDataFrame | None = None,
        locations: Locations | None = None,
        parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(df, FlowDataFrame):
            super().__init__(df.df)
            self.tessellation = getattr(df, "tessellation", tessellation)
            self.locations = getattr(df, "locations", locations)
            self.tile_id = getattr(df, "tile_id", tile_id)
            self.parameters = getattr(df, "parameters", {})
            self._info = getattr(df, "_info", None)
            return

        self.locations = locations
        self.tessellation = locations if locations is not None else tessellation
        self.tile_id = tile_id
        self.parameters = {} if parameters is None else parameters
        self._info = None

        frame = self._coerce_frame(df, kwargs.get("columns"))
        frame = _rename_native_columns(frame, {origin: ORIGIN, destination: DESTINATION, flow: FLOW})
        super().__init__(frame)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_frame(
        df: IntoDataFrame | dict[str, Any] | list[Any] | np.ndarray | None, columns: list[str] | None
    ) -> IntoDataFrame:
        """Turn None, a dict or row-major data into a pyarrow.Table; other dataframes pass through."""
        if df is None:
            return pa.table({})
        if isinstance(df, dict):
            return pa.table(df)
        if isinstance(df, (list, np.ndarray)):
            if len(df) == 0:
                return pa.table({})
            return _rows_to_table(df, columns or [str(i) for i in range(len(df[0]))])
        return df

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_flow(self, origin_id: str, destination_id: str) -> int | float:
        """Return the flow between two tile IDs (0 if no such pair exists).

        Parameters
        ----------
        origin_id : str
            Origin tile identifier.
        destination_id : str
            Destination tile identifier.

        Returns
        -------
        int or float
            Flow value, or 0 if the pair is not present.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> flows = pd.DataFrame({
        ...     "origin": ["A", "A", "B"],
        ...     "destination": ["A", "B", "A"],
        ...     "flow": [100, 50, 30],
        ... })
        >>> fdf = fastmob.FlowDataFrame(flows)
        >>> fdf.get_flow("A", "B")
        50
        >>> fdf.get_flow("B", "C")
        0
        """
        nw_df = _from_native(self.df)
        matches = nw_df.filter((nw.col(ORIGIN) == origin_id) & (nw.col(DESTINATION) == destination_id))
        if len(matches) == 0:
            return 0
        return matches.get_column(FLOW).to_list()[0]

    def common_part_of_commuters(self, other: FlowDataFrame) -> float:
        """Compare sparse OD flows with another FlowDataFrame using Rust CPC.

        Parameters
        ----------
        other : FlowDataFrame
            Reference sparse OD flows with the same location identity scheme.

        Returns
        -------
        float
            Common part of commuters score.

        Examples
        --------
        >>> score = flows.common_part_of_commuters(reference_flows)  # doctest: +SKIP
        """
        from fastmob.measures.evaluation.cpc import common_part_of_commuters

        return common_part_of_commuters(self, other)

    def common_part_of_links(self, other: FlowDataFrame) -> float:
        """Return the common part of links score against another flow table.

        Parameters
        ----------
        other : FlowDataFrame
            Reference sparse OD flows.

        Returns
        -------
        float
            Common part of links score.

        Examples
        --------
        >>> score = flows.common_part_of_links(reference_flows)  # doctest: +SKIP
        """
        from fastmob.measures.evaluation.cpc import common_part_of_links

        return common_part_of_links(self, other)

    def settings_from(self, other: FlowDataFrame) -> None:
        """Copy metadata attributes from another FlowDataFrame.

        Parameters
        ----------
        other : FlowDataFrame
            Source FlowDataFrame to copy attributes from.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> flows = pd.DataFrame({"origin": ["A"], "destination": ["B"], "flow": [10]})
        >>> fdf1 = fastmob.FlowDataFrame(flows.copy())
        >>> fdf2 = fastmob.FlowDataFrame(flows.copy(), parameters={"year": 2020})
        >>> fdf1.settings_from(fdf2)
        >>> fdf1.parameters
        {'year': 2020}
        """
        self.tessellation = getattr(other, "tessellation", self.tessellation)
        self.tile_id = getattr(other, "tile_id", self.tile_id)
        self.parameters = dict(getattr(other, "parameters", self.parameters))

    def get_geometry(self, tile_id: str) -> BaseGeometry:
        """Return the geometry of a tessellation tile.

        Parameters
        ----------
        tile_id : str
            Identifier of the tile to look up.

        Returns
        -------
        shapely geometry
            The geometry associated with *tile_id* in the tessellation.

        Raises
        ------
        ValueError
            If no tessellation is attached or the tile ID is not found.

        Examples
        --------
        >>> import fastmob  # doctest: +SKIP
        >>> fdf = fastmob.data.load_dataset("flow_foursquare_nyc")  # doctest: +SKIP
        >>> geom = fdf.get_geometry("36005")  # doctest: +SKIP
        """
        if self.tessellation is None:
            raise ValueError("No tessellation attached to this FlowDataFrame.")

        tile_id_str = str(tile_id)
        col = self.tile_id  # column name in the tessellation GeoDataFrame
        matches = self.tessellation[self.tessellation[col].astype(str) == tile_id_str]
        if len(matches) == 0:
            raise ValueError(f'tile_id "{tile_id}" is not present in the tessellation.')
        return matches.geometry.iloc[0]

    # ------------------------------------------------------------------
    # Conversion methods
    # ------------------------------------------------------------------

    def to_matrix(self) -> np.ndarray:
        """Convert the flow table to a numpy matrix.

        1. Order the tiles as in the tessellation if there is one, else as the sorted union of all origin and
           destination IDs. IDs are compared as strings, a whole float like an integer.
        2. Put each flow at ``[origin, destination]``; a repeated pair keeps its last value.

        Returns
        -------
        numpy.ndarray
            Square flow matrix of shape ``(n_tiles, n_tiles)``.

        Examples
        --------
        >>> import pandas as pd
        >>> import fastmob
        >>> flows = pd.DataFrame({
        ...     "origin": ["A", "A", "B"],
        ...     "destination": ["A", "B", "A"],
        ...     "flow": [100, 50, 30],
        ... })
        >>> fdf = fastmob.FlowDataFrame(flows)
        >>> fdf.to_matrix()
        array([[100.,  50.],
               [ 30.,   0.]])
        """
        if len(self.df) == 0:
            return np.zeros((0, 0))

        nw_df = _from_native(self.df)
        origins = nw_df.get_column(ORIGIN).to_list()
        destinations = nw_df.get_column(DESTINATION).to_list()
        if self.tessellation is not None and self.tile_id in self.tessellation:
            tile_ids = [self._key(value) for value in self.tessellation[self.tile_id].values]
        else:
            tile_ids = sorted({self._key(value) for value in origins} | {self._key(value) for value in destinations})

        index = {tile_id: i for i, tile_id in enumerate(tile_ids)}
        matrix = np.zeros((len(tile_ids), len(tile_ids)), dtype=float)
        flows = nw_df.get_column(FLOW).to_list()
        for origin, destination, flow in zip(origins, destinations, flows):
            matrix[index[self._key(origin)], index[self._key(destination)]] = flow
        return matrix

    @staticmethod
    def _key(value: object) -> str:
        """Return a tile ID as the string it is matched by (``2.0`` and ``2`` are the same tile)."""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
