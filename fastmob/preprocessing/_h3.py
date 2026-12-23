"""Convert between coordinates and H3 cells."""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals as nw
import pyarrow as pa
import pyarrow.compute as pc

from fastmob._core import h3_to_latlng_arrow as _h3_to_latlng_arrow
from fastmob._core import latlng_to_h3_arrow as _latlng_to_h3_arrow
from fastmob._core import latlng_to_h3_numpy as _latlng_to_h3_numpy
from fastmob.constants import LAT_CANDIDATES, LNG_CANDIDATES, NO_CELL
from fastmob.core.base import BaseDataFrame, unwrap_native
from fastmob.utils._common import (
    _as_arrow,
    _backend_values,
    _column_attribute,
    _from_native,
    _is_arrow_backed,
    _own_data,
    _pick_existing_column,
    _uint64_series,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame


def latlng_to_h3(
    traj: IntoDataFrame | BaseDataFrame,
    resolution: int = 9,
    *,
    lat_col: str | None = None,
    lng_col: str | None = None,
    output_col: str = "h3_cell",
) -> IntoDataFrame:
    """Convert each row's (lat, lng) to an H3 cell index, Rust-accelerated.

    Rows with a missing (null or NaN) or infinite coordinate get a null cell
    rather than failing the whole batch. A pandas column with a null
    cell has the nullable ``UInt64`` type, so that no cell is rounded.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Trajectory in any eager Narwhals backend.
    resolution : int, optional
        H3 resolution, 0-15. Default 9.
    lat_col : str, optional
        Latitude column; auto-detected when None.
    lng_col : str, optional
        Longitude column; auto-detected when None.
    output_col : str, optional
        Name of the new column holding the H3 cell index.

    Returns
    -------
    DataFrame
        `traj` with `output_col` added, in the same backend as input.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import latlng_to_h3
    >>> df = pd.DataFrame({"lat": [37.769377], "lng": [-122.388519]})
    >>> result = latlng_to_h3(df, resolution=9)
    >>> hex(result["h3_cell"].iloc[0])
    '0x89283082e73ffff'
    """
    df = _from_native(unwrap_native(traj))
    lat_col = lat_col or _column_attribute(traj, "lat_col")
    lng_col = lng_col or _column_attribute(traj, "lng_col")
    if lat_col is None:
        lat_col = _pick_existing_column(df.columns, LAT_CANDIDATES)
    if lng_col is None:
        lng_col = _pick_existing_column(df.columns, LNG_CANDIDATES)
    if lat_col is None or lng_col is None:
        raise ValueError(
            "Could not find latitude/longitude column(s). "
            f"Available columns: {df.columns}. Pass lat_col/lng_col explicitly."
        )

    convert = _latlng_to_h3_arrow if _is_arrow_backed(df) else _latlng_to_h3_numpy
    # Integer and string coordinates are read as numbers; the returned frame keeps its own columns.
    lats, lngs = (_backend_values(df.get_column(column).cast(nw.Float64)) for column in (lat_col, lng_col))
    raw_cells = convert(lats, lngs, resolution)
    cells = _as_arrow(raw_cells)

    # `.alias` is needed as well as the name argument: for an Arrow array the backend's series constructor can
    # keep the array's own (empty) field name.
    if not _is_arrow_backed(df):
        # The NumPy kernel cannot return a null, and marks such a row with a value no cell has.
        invalid = pc.equal(cells, pa.scalar(NO_CELL, pa.uint64()))
        if pc.any(invalid).as_py():
            cells = pc.if_else(invalid, pa.scalar(None, pa.uint64()), cells)
    if df.implementation.is_pandas_like():
        new_col = _uint64_series(df, output_col, cells)
    else:
        new_col = nw.new_series(output_col, cells, backend=df.implementation).alias(output_col)
    result = df.with_columns(new_col)
    return _own_data(result.to_native(), output_col)


latlng_to_h3.__module__ = "fastmob.preprocessing"


def h3_to_latlng(
    traj: IntoDataFrame | BaseDataFrame,
    *,
    h3_col: str = "h3_cell",
    lat_col: str = "center_lat",
    lng_col: str = "center_lng",
) -> IntoDataFrame:
    """Convert each H3 cell to its geographic center coordinates.

    Null or invalid H3 cells produce null latitude and longitude values.

    Parameters
    ----------
    traj : dataframe or TrajDataFrame
        Dataframe with an H3 cell column; any eager Narwhals backend.
    h3_col : str, optional
        Input column of integer H3 cell indexes.
    lat_col : str, optional
        Output column for the latitude of each cell centre.
    lng_col : str, optional
        Output column for the longitude of each cell centre.

    Returns
    -------
    DataFrame
        `traj` with the two centroid columns added, in the same backend as
        input.

    Raises
    ------
    ValueError
        When ``h3_col`` is missing or does not hold integers.

    Examples
    --------
    >>> import pandas as pd
    >>> from fastmob.preprocessing import h3_to_latlng, latlng_to_h3
    >>> cells = latlng_to_h3(pd.DataFrame({"lat": [37.769377], "lng": [-122.388519]}))
    >>> result = h3_to_latlng(cells)
    >>> round(result["center_lat"].iloc[0], 5)
    37.76927
    """
    df = _from_native(unwrap_native(traj))
    if h3_col not in df.columns:
        raise ValueError(f"Could not find H3 cell column {h3_col!r}. Available columns: {df.columns}")

    cells = _as_arrow(df.get_column(h3_col))
    if not pa.types.is_uint64(cells.type):
        if not pa.types.is_integer(cells.type):
            raise ValueError(f"H3 cell column {h3_col!r} must contain integer H3 indexes")
        cells = cells.cast(pa.uint64(), safe=False)
    center_lats, center_lngs = _h3_to_latlng_arrow(cells)
    arrow = nw.from_arrow(
        pa.table({lat_col: center_lats, lng_col: center_lngs}),
        backend=df.implementation,
    )
    result = df.with_columns(
        arrow.get_column(lat_col).alias(lat_col),
        arrow.get_column(lng_col).alias(lng_col),
    )
    return _own_data(result.to_native(), lat_col, lng_col)


h3_to_latlng.__module__ = "fastmob.preprocessing"
