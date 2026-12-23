"""The scikit-mobility dataset API: list the bundled dataset definitions, download one and build it.

A dataset is a folder ``datasets/<name>/`` holding ``<name>.json`` (where to download it from) and ``<name>.py``, a
`DatasetBuilder` subclass called ``<name>`` that turns the downloaded files into an object. `load_dataset` runs:

1. Import the builder and read its metadata.
2. Download the file into ``$XDG_CACHE_HOME/fastmob_data`` (or ``~/.cache/fastmob_data``), check its hash, unpack it.
3. Call the builder's ``prepare`` on the files.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import tarfile
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from fastmob.data._frames import TrajDataFrame
from fastmob.utils._common import _from_native

if TYPE_CHECKING:
    from typing import Union

    import geopandas as gpd
    import pyarrow as pa

    from fastmob.data._frames import FlowDataFrame

    # What the dataset builders return.
    Dataset = Union[TrajDataFrame, FlowDataFrame, gpd.GeoDataFrame, pa.Table]


class DatasetInfo(TypedDict):
    """The contents of a dataset's JSON file."""

    name: str
    description: str
    url: str
    hash: str  # SHA-256 of the download, or "" to skip the check
    auth: str  # "yes" or "no"
    data_type: str
    download_format: str  # "zip", "tar" or ""
    sep: str
    encoding: str


DATASETS_DIR = Path(__file__).parent / "datasets"


class DatasetBuilder(ABC):
    """Base class for dataset-specific builders."""

    def __init__(self) -> None:
        self.dataset_info = get_dataset_info(self.__class__.__name__)

    @abstractmethod
    def prepare(self, full_path_files: list[str]) -> Dataset:
        """Turn the downloaded files (a list of paths) into the dataset object; implemented by each dataset builder.

        Parameters
        ----------
        full_path_files : list of str
            The downloaded or extracted files.

        Returns
        -------
        TrajDataFrame, FlowDataFrame, GeoDataFrame or pyarrow.Table
            The dataset.

        Examples
        --------
        A builder is named after its dataset and turns the downloaded files into the returned object.

        >>> import tempfile
        >>> from pathlib import Path
        >>> from fastmob.data.datasets.foursquare_nyc.foursquare_nyc import foursquare_nyc
        >>> row = ["470", "v1", "c1", "Bar", "40.72", "-74.00", "-240", "Tue Apr 03 18:00:09 +0000 2012"]
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = Path(folder, "dataset_TSMC2014_NYC.txt")
        ...     _ = path.write_text("\\t".join(row), encoding="ISO-8859-1")
        ...     checkins = foursquare_nyc().prepare([str(path)])
        >>> len(checkins), checkins["uid"].to_pylist()
        (1, [470])
        """


def load_dataset(
    name: str, drop_columns: bool = False, auth: tuple[str, str] | None = None, show_progress: bool = False
) -> Dataset:
    """Load dataset.

    Load one of the datasets that are present in the repository of scikit-mobility.

    Parameters
    ----------
    name : str
        The name of the dataset to load (e.g., ``foursquare_nyc``).
    drop_columns : bool, optional
        Whether to keep additional columns when returning a TrajDataFrame. The default is ``False``.
    auth : tuple of str, optional
        Pair of strings ``(user, password)`` used when the dataset requires authentication.
        The default is ``None``.
    show_progress : bool, optional
        Accepted for scikit-mobility compatibility; no progress bar is shown.

    Returns
    -------
    TrajDataFrame or FlowDataFrame or GeoDataFrame or pyarrow.Table
        An object containing the downloaded dataset, with the metadata in ``_info`` where it can be set.

    Examples
    --------
    >>> from fastmob.data import load_dataset, list_datasets
    >>> tdf_nyc = load_dataset("foursquare_nyc", drop_columns=True)
    >>> print(tdf_nyc.head())
       uid        lat        lng                  datetime
    0  470  40.719810 -74.002581 2012-04-03 18:00:09+00:00
    1  979  40.606800 -74.044170 2012-04-03 18:00:25+00:00
    2   69  40.716162 -73.883070 2012-04-03 18:02:24+00:00
    3  395  40.745164 -73.982519 2012-04-03 18:02:41+00:00
    4   87  40.740104 -73.989658 2012-04-03 18:03:00+00:00
    """
    if type(name) is not str:
        raise ValueError("The argument `name` must be a string.")
    if type(drop_columns) is not bool:
        raise ValueError("The argument `drop_columns` must be a boolean.")
    if auth is not None:
        if len(auth) != 2:
            raise ValueError("The argument `auth` must have length 2.")
        if type(auth[0]) is not str or type(auth[1]) is not str:
            raise ValueError("The argument `auth` must be a pair of strings.")
    if type(show_progress) is not bool:
        raise ValueError("The argument `show_progress` must be a boolean.")

    short_name = name.removesuffix(".py")
    try:
        module = importlib.import_module(f".datasets.{short_name}.{short_name}", package="fastmob.data")
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name.startswith("fastmob.data.datasets") or exc.name == short_name):
            raise ValueError("Dataset name not found. Please use `list_datasets()` to list all the available datasets.")
        raise

    dataset_class = getattr(module, short_name)
    dataset_instance = dataset_class()
    dataset_info = dataset_instance.dataset_info
    hash_value = None if dataset_info["hash"] == "" else dataset_info["hash"]

    if dataset_info["auth"] == "yes":
        if auth is None or len(auth) != 2:
            raise ValueError("`auth` should be a pair (username, password) used for the authentication.")
    else:
        auth = ()

    full_path_files = _fastmob_downloader(
        dataset_info["url"],
        hash_value,
        auth=auth,
        download_format=dataset_info["download_format"],
        show_progress=show_progress,
    )
    dataset = dataset_instance.prepare(full_path_files)

    if isinstance(dataset, TrajDataFrame) and drop_columns:
        columns = _from_native(dataset.df).select("uid", "lat", "lng", "datetime")
        dataset = TrajDataFrame(
            columns.to_native(),
            crs=getattr(dataset, "crs", None),
            parameters=getattr(dataset, "parameters", None),
        )

    try:
        dataset._info = dataset_info
    except Exception:  # noqa: BLE001, S110
        pass

    return dataset


def list_datasets(
    details: bool = False, data_types: str | list[str] | None = None
) -> list[str] | dict[str, DatasetInfo]:
    """List datasets.

    List all the names of the datasets available in the data module of scikit-mobility.

    Parameters
    ----------
    details : bool, optional
        Whether to return full metadata for each dataset instead of the name only.
        The default is ``False``.
    data_types : str or list of str, optional
        Specify which dataset types to show. Accepted values: ``"trajectory"``, ``"flow"``,
        ``"shape"``, ``"auxiliar"``. The default is ``None`` (all types).

    Returns
    -------
    list of str or dict
        A list of dataset names, or a dict mapping name to metadata when ``details=True``.

    Examples
    --------
    >>> from fastmob.data import list_datasets
    >>> list_datasets()
    ['flow_foursquare_nyc', 'foursquare_nyc', 'nyc_boundaries', 'parking_san_francisco', 'taxi_san_francisco']
    """
    if type(details) is not bool:
        raise ValueError("The argument `details` must be a boolean.")
    if data_types is not None and type(data_types) is not str and not all(isinstance(item, str) for item in data_types):
        raise ValueError("The argument `data_types` must be a list of strings.")

    names = sorted(
        path.name
        for path in DATASETS_DIR.iterdir()
        if path.is_dir() and not path.name.startswith("__") and (path / f"{path.name}.json").is_file()
    )
    if not details and data_types is None:
        return names

    if isinstance(data_types, str):
        data_types = [data_types]

    datasets = {}
    for name in names:
        info = get_dataset_info(name)
        if data_types is None or info.get("data_type") in data_types:
            datasets[name] = info

    if details:
        return datasets
    return list(datasets)


def get_dataset_info(name: str) -> DatasetInfo | int:
    """Get dataset info.

    Return the metadata stored in the JSON file associated with the dataset.

    Parameters
    ----------
    name : str
        The name of the dataset to query (e.g., ``foursquare_nyc``).

    Returns
    -------
    dict or int
        The dataset metadata, or -1 (after printing a message) when there is no JSON file for ``name``.

    Examples
    --------
    >>> from fastmob.data import get_dataset_info
    >>> get_dataset_info("foursquare_nyc")
    {'name': 'Foursquare_NYC',
     'description': 'Dataset containing the Foursquare checkins of individuals moving in New York City',
     'url': 'http://www-public.it-sudparis.eu/~zhang_da/pub/dataset_tsmc2014.zip',
     'hash': 'cbe3fdab373d24b09b5fc53509c8958c77ff72b6c1a68589ce337d4f9a80235b',
     'auth': 'no',
     'data_type': 'trajectory',
     'download_format': 'zip',
     'sep': '\\t',
     'encoding': 'ISO-8859-1'}
    """
    path_info = DATASETS_DIR / name / f"{name}.json"
    try:
        with path_info.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        print("Missing .json file")
        return -1


def _home_cache_dir() -> Path:
    """Return where `load_dataset` keeps downloads: ``fastmob_data`` under the user's cache directory."""
    root = os.environ.get("XDG_CACHE_HOME")
    if root:
        return Path(root) / "fastmob_data"
    return Path.home() / ".cache" / "fastmob_data"


def _fastmob_downloader(
    url: str,
    known_hash: str | None,
    download_format: str | None = None,
    auth: tuple[str, ...] = (),
    show_progress: bool = False,
) -> list[str]:
    """Download ``url`` into the cache and return the paths of its files.

    1. Download it unless a file of that name is already cached.
    2. With ``known_hash``, verify its SHA-256.
    3. Unpack a ``"zip"`` or ``"tar"`` download once, and list the extracted files.

    Parameters
    ----------
    url : str
        File to download.
    known_hash : str or None
        Expected SHA-256, or None to skip the check.
    download_format : str, optional
        ``"zip"`` or ``"tar"``; anything else keeps the file as it is.
    auth : tuple of str, optional
        ``(user, password)`` for HTTP basic authentication, or empty.
    show_progress : bool, optional
        Ignored.

    Returns
    -------
    list of str
        The downloaded file, or every file extracted from it in path order.

    Raises
    ------
    ValueError
        On a hash mismatch.

    Examples
    --------
    >>> paths = _fastmob_downloader("https://example.org/data.zip", None, "zip")  # doctest: +SKIP
    """
    del show_progress
    cache_dir = _home_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_name = _download_file_name(url)
    destination = cache_dir / file_name

    if not destination.exists():
        _download_url(url, destination, auth=auth)
    if known_hash is not None:
        _verify_sha256(destination, known_hash)

    if download_format == "zip":
        out_dir = cache_dir / f"{destination.stem}_unzipped"
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(destination) as archive:
                archive.extractall(out_dir)
        files = _iter_files(out_dir)
    elif download_format == "tar":
        out_dir = cache_dir / f"{destination.name}_untarred"
        if not out_dir.exists():
            _extract_tar(destination, out_dir)
        files = _iter_files(out_dir)
    else:
        files = [destination]

    return [str(path) for path in files]


def _extract_tar(path: Path, out_dir: Path) -> None:
    """Unpack the tar file at ``path`` into ``out_dir``, refusing members that would reach outside it.

    Nothing is left behind if a member is refused, so that a later call does not serve half an archive.
    """
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("Unpacking a tar download safely needs Python 3.9.17, 3.10.12, 3.11.4 or newer.")
    with tarfile.open(path) as archive:
        try:
            archive.extractall(out_dir, filter="data")
        except BaseException:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise


def _download_file_name(url: str) -> str:
    """Return the URL's last path segment, or a hash of the URL when it has none."""
    parsed_name = urllib.request.urlparse(url).path.rsplit("/", 1)[-1]
    return parsed_name or hashlib.sha256(url.encode("utf-8")).hexdigest()


def _download_url(url: str, destination: Path, auth: tuple[str, ...] = ()) -> None:
    """Stream ``url`` into ``destination``, with basic authentication when ``auth`` is given."""
    request = urllib.request.Request(url)
    if auth:
        import base64

        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode()).decode("ascii")
        request.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(request) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _verify_sha256(path: Path, known_hash: str) -> None:
    """Raise ValueError unless the file at ``path`` has the SHA-256 ``known_hash``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != known_hash:
        raise ValueError(f"Hash mismatch for downloaded dataset {path.name}.")


def _iter_files(root: Path) -> Iterable[Path]:
    """Return every file under ``root``, in path order."""
    return sorted((path for path in root.rglob("*") if path.is_file()), key=lambda path: path.as_posix())
