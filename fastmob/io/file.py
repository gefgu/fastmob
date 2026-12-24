"""Read and write trajectory files: CSV/parquet tables and GeoLife ``.plt`` directories."""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv

from fastmob.core import TrajDataFrame
from fastmob.utils import _arrow_io
from fastmob.utils._common import _from_native

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

_GEOLIFE_PLT_HEADER_ROWS = 6
_GEOLIFE_PLT_COLUMN_NAMES = ["lat", "lng", "_reserved", "_altitude", "_days", "date", "time"]
_GEOLIFE_PLT_COLUMN_TYPES = {"lat": pa.float64(), "lng": pa.float64(), "date": pa.string(), "time": pa.string()}
_GEOLIFE_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _skip_invalid_plt_row(_row: pa_csv.InvalidRow) -> str:
    return "skip"


def _parse_geolife_plt(plt_path: Path, user_id: str, encoding: str) -> pa.Table:
    """Parse one ``.plt`` file into a ``uid``, ``lat``, ``lng``, ``datetime`` table.

    1. Read the CSV after its six header lines, skipping malformed rows.
    2. Join the date and time columns and parse them as ``timestamp[us]``.
    3. Attach ``user_id`` to every row.
    """
    table = pa_csv.read_csv(
        str(plt_path),
        read_options=pa_csv.ReadOptions(
            skip_rows=_GEOLIFE_PLT_HEADER_ROWS,
            column_names=_GEOLIFE_PLT_COLUMN_NAMES,
            encoding=encoding,
            use_threads=False,
        ),
        parse_options=pa_csv.ParseOptions(delimiter=",", invalid_row_handler=_skip_invalid_plt_row),
        convert_options=pa_csv.ConvertOptions(
            include_columns=["lat", "lng", "date", "time"], column_types=_GEOLIFE_PLT_COLUMN_TYPES
        ),
    )
    datetime_str = pc.binary_join_element_wise(table["date"], table["time"], " ")
    datetime_col = pc.strptime(datetime_str, format=_GEOLIFE_DATETIME_FORMAT, unit="us")
    uid_col = pa.array([user_id] * table.num_rows, type=pa.string())
    return pa.table({"uid": uid_col, "lat": table["lat"], "lng": table["lng"], "datetime": datetime_col})


def read(filename: str | os.PathLike[str], **kwargs: Any) -> TrajDataFrame:
    """Read a trajectory table from disk and return a `TrajDataFrame`.

    CSV and delimited text files are read with `pyarrow.csv.read_csv`; parquet
    files are read with `pyarrow.parquet.read_table`.

    Parameters
    ----------
    filename : str or path
        path and name of the file to read.
    **kwargs : dict
        For parquet files, passed to `pyarrow.parquet.read_table`. For CSV/
        delimited files, passed to `fastmob.utils._arrow_io.read_delimited`
        (accepts ``delimiter``, ``encoding``, ``header``, ``column_names``,
        plus any `pyarrow.csv.ConvertOptions` keyword).

    Returns
    -------
    TrajDataFrame
        object loaded from file.

    Examples
    --------
    >>> from fastmob.io import read  # doctest: +SKIP
    >>> tdf = read("trajectories.csv")  # doctest: +SKIP
    """
    path = Path(filename)
    if path.suffix.lower() == ".parquet":
        table = _arrow_io.read_parquet(path, **kwargs)
    else:
        table = _arrow_io.read_delimited(path, **kwargs)
    return TrajDataFrame(table)


def write(tdf: TrajDataFrame | IntoDataFrame, filename: str | os.PathLike[str], **kwargs: Any) -> None:
    """Write a trajectory dataframe to disk.

    CSV and delimited text files are written with `pyarrow.csv.write_csv`;
    parquet files are written with `pyarrow.parquet.write_table`. The input
    is materialized as a pyarrow.Table via Narwhals first, so any
    Narwhals-compatible backend (pandas, polars, pyarrow, ...) is accepted
    regardless of `tdf`'s own backend.

    Parameters
    ----------
    tdf : TrajDataFrame or dataframe
        TrajDataFrame object (or any Narwhals-compatible dataframe) that
        will be saved.
    filename : str or path
        path and name of the output file.
    **kwargs : dict
        For parquet files, passed to `pyarrow.parquet.write_table`. For CSV/
        delimited files, passed to `pyarrow.csv.WriteOptions`.

    Returns
    -------
    None

    Examples
    --------
    >>> from fastmob.io import write  # doctest: +SKIP
    >>> write(tdf, "trajectories.parquet")  # doctest: +SKIP
    """
    path = Path(filename)
    native = tdf.df if isinstance(tdf, TrajDataFrame) else tdf
    table = _from_native(native).to_arrow()
    if path.suffix.lower() == ".parquet":
        return _arrow_io.write_parquet(table, path, **kwargs)
    return _arrow_io.write_delimited(table, path, **kwargs)


def load_geolife_trajectories(
    path: str | os.PathLike[str], user_ids: Iterable[str | int] | None = None, **kwargs: Any
) -> TrajDataFrame:
    """Load Microsoft GeoLife `.plt` trajectory files into a `TrajDataFrame`.

    1. Find every ``.plt`` file under ``path``; its user is the nearest three-digit folder name.
    2. Keep the files of the requested users.
    3. Parse them in parallel threads and concatenate.

    Parameters
    ----------
    path : str or path
        local path of the directory 'Geolife Trajectories 1.3/'
    user_ids : iterable of str or int, optional
        User IDs to load, matched against the folder names as strings (``"000"``, not ``0``). None loads all users.
        When no file matches (an empty list included), a ValueError is raised.
    **kwargs : dict
        Additional keyword arguments passed to the `TrajDataFrame` constructor.
        ``encoding`` (default ``"utf-8"``) is applied when reading each `.plt`
        file and is not forwarded to `TrajDataFrame`.

    Returns
    -------
    TrajDataFrame
        a TrajDataFrame with ``uid`` (string), ``lat``/``lng`` (float64), and
        ``datetime`` (parsed as ``timestamp[us]``) columns.

    Examples
    --------
    >>> from fastmob.io import load_geolife_trajectories  # doctest: +SKIP
    >>> tdf = load_geolife_trajectories("Geolife Trajectories 1.3/", user_ids=["000"])  # doctest: +SKIP
    """
    root = Path(path)
    encoding = kwargs.pop("encoding", "utf-8")
    user_filter = None if user_ids is None else {str(user_id) for user_id in user_ids}
    jobs = []
    for plt_path in sorted(root.rglob("*.plt")):
        parts = plt_path.parts
        user_id = next((part for part in reversed(parts) if part.isdigit() and len(part) == 3), plt_path.parent.name)
        if user_filter is not None and user_id not in user_filter:
            continue
        jobs.append((plt_path, user_id))

    if not jobs:
        wanted = "" if user_filter is None else f" for user ids {sorted(user_filter)}"
        raise ValueError(f"No GeoLife .plt files found under {str(root)!r}{wanted}.")

    max_workers = min(64, (os.cpu_count() or 4) * 4)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        tables = list(executor.map(lambda job: _parse_geolife_plt(job[0], job[1], encoding), jobs))
    return TrajDataFrame(pa.concat_tables(tables), **kwargs)
