"""A road or rail graph saved as two Parquet files that remember which request built them.

Each file stores the request (bounding box, release, mode, ...) and a random generation id in its schema
metadata. A pair is reused only when both files match the request and come from the same write.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from ._tables import _EDGES_SCHEMA, _NODES_SCHEMA

_ROAD_CACHE_KEY = b"fastmob.road_key"
_ROAD_CACHE_GENERATION = b"fastmob.road_generation"


def _read_cached_graph(paths: tuple[Path, Path], key: bytes) -> tuple[pa.Table, pa.Table] | None:
    """Read a saved graph, or return None when it cannot be reused.

    1. Open both files; a missing or unreadable one means no cache.
    2. Require the expected columns, the same request ``key`` and the same generation in both.

    Parameters
    ----------
    paths : tuple of pathlib.Path
        The nodes and edges files.
    key : bytes
        The serialised request.

    Returns
    -------
    tuple of pyarrow.Table or None
        ``(nodes, edges)`` without schema metadata.

    Examples
    --------
    >>> from pathlib import Path
    >>> _read_cached_graph((Path("missing-nodes.parquet"), Path("missing-edges.parquet")), b"{}") is None
    True
    """
    try:
        with pq.ParquetFile(paths[0]) as nodes_file, pq.ParquetFile(paths[1]) as edges_file:
            files = (nodes_file, edges_file)
            schemas = [file.schema_arrow for file in files]
            metadata = [schema.metadata or {} for schema in schemas]
            generation = metadata[0].get(_ROAD_CACHE_GENERATION)
            if generation and all(
                schema.equals(expected, check_metadata=False)
                and tags.get(_ROAD_CACHE_KEY) == key
                and tags.get(_ROAD_CACHE_GENERATION) == generation
                for expected, schema, tags in zip((_NODES_SCHEMA, _EDGES_SCHEMA), schemas, metadata)
            ):
                nodes, edges = (file.read().replace_schema_metadata(None) for file in files)
                return nodes, edges
    except (FileNotFoundError, pa.ArrowInvalid):
        pass
    return None


def _write_cached_graph(tables: tuple[pa.Table, pa.Table], paths: tuple[Path, Path], key: bytes) -> None:
    """Save a graph for `_read_cached_graph`.

    1. Write each table, tagged with the request and a new generation id, into a temporary directory beside
       its target.
    2. Once both are written, move them into place, so a reader never sees a half-written file.

    Parameters
    ----------
    tables : tuple of pyarrow.Table
        ``(nodes, edges)``.
    paths : tuple of pathlib.Path
        The nodes and edges files.
    key : bytes
        The serialised request.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from ._tables import _GraphTables
    >>> tables = _GraphTables().to_arrow()
    >>> with TemporaryDirectory() as folder:
    ...     paths = (Path(folder) / "nodes.parquet", Path(folder) / "edges.parquet")
    ...     _write_cached_graph(tables, paths, b"{}")
    ...     _read_cached_graph(paths, b"{}")[0].num_rows
    0
    """
    generation = uuid4().hex.encode()
    temporary_paths = []
    temporary_directories = []
    try:
        for table, path in zip(tables, paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_directory = TemporaryDirectory(dir=path.parent)
            temporary_directories.append(temporary_directory)
            temporary_paths.append(Path(temporary_directory.name) / path.name)
            tags = {_ROAD_CACHE_KEY: key, _ROAD_CACHE_GENERATION: generation}
            pq.write_table(table.replace_schema_metadata(tags), temporary_paths[-1])
        for temporary, path in zip(temporary_paths, paths):
            temporary.replace(path)
    finally:
        for temporary_directory in temporary_directories:
            temporary_directory.cleanup()
