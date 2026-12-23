"""`load_dataset` and the dataset catalogue, with the downloads served from memory."""

from __future__ import annotations

import base64
import hashlib
import io
import zipfile
from types import SimpleNamespace

import pandas as pd
import pytest
from fastmob.data import get_dataset_info, list_datasets, load, load_dataset

NAMES = ["flow_foursquare_nyc", "foursquare_nyc", "nyc_boundaries", "parking_san_francisco", "taxi_san_francisco"]
CHECKIN = "7\tv\tc\tBar\t40.7\t-74.0\t-240\tTue Apr 03 18:00:09 +0000 2012\n"


def _zip(**members: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture()
def server(monkeypatch, tmp_path):
    """Serve ``server.content`` for every request and record the requests; downloads go to a temporary cache."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    served = SimpleNamespace(content=b"", requests=[])

    def urlopen(request):
        served.requests.append(request)
        return io.BytesIO(served.content)

    monkeypatch.setattr(load.urllib.request, "urlopen", urlopen)
    return served


def _with_hash(monkeypatch, content: bytes) -> None:
    """Make the datasets expect ``content`` instead of the file published."""
    real = load.get_dataset_info

    def info(name):
        found = dict(real(name))
        if found["hash"]:
            found["hash"] = hashlib.sha256(content).hexdigest()
        return found

    monkeypatch.setattr(load, "get_dataset_info", info)


def test_load_dataset_downloads_once_and_builds_the_dataset(server, monkeypatch) -> None:
    server.content = _zip(**{"dataset_TSMC2014_NYC.txt": CHECKIN.encode("ISO-8859-1")})
    _with_hash(monkeypatch, server.content)

    full = load_dataset("foursquare_nyc")
    trimmed = load_dataset("foursquare_nyc.py", drop_columns=True)

    assert [request.full_url for request in server.requests] == [get_dataset_info("foursquare_nyc")["url"]]
    assert full.df["uid"].to_pylist() == [7] and len(full.df.column_names) > 4
    assert trimmed.df.column_names == ["uid", "lat", "lng", "datetime"]
    assert full._info["name"] == trimmed._info["name"] == "Foursquare_NYC"


def test_a_download_with_another_hash_is_refused(server) -> None:
    server.content = _zip(**{"dataset_TSMC2014_NYC.txt": b"tampered"})

    with pytest.raises(ValueError, match="Hash mismatch"):
        load_dataset("foursquare_nyc")


def test_a_dataset_without_info_attribute_is_returned_as_it_is(server) -> None:
    server.content = b"POST_ID,LATITUDE\n1,37.7\n"

    table = load_dataset("parking_san_francisco")

    assert table.to_pydict() == {"POST_ID": [1], "LATITUDE": [37.7]}


def test_credentials_are_sent_as_basic_authentication(server, tmp_path) -> None:
    url = get_dataset_info("taxi_san_francisco")["url"]
    server.content = b""

    load._fastmob_downloader(url, None, auth=("me", "secret"))

    assert server.requests[0].get_header("Authorization") == "Basic " + base64.b64encode(b"me:secret").decode()


def test_the_shape_dataset_reads_its_shapefile(server, tmp_path) -> None:
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely.geometry")
    folder = tmp_path / "shape"
    folder.mkdir()
    gpd.GeoDataFrame({"BoroName": ["x"]}, geometry=[shapely.box(0, 0, 1, 1)], crs="EPSG:4326").to_file(
        folder / "nybb.shp"
    )
    server.content = _zip(**{path.name: path.read_bytes() for path in folder.iterdir()})

    boroughs = load_dataset("nyc_boundaries")

    assert boroughs["BoroName"].tolist() == ["x"]
    assert boroughs.total_bounds.tolist() == [0.0, 0.0, 1.0, 1.0]


def test_the_shape_dataset_says_how_to_install_geopandas(monkeypatch) -> None:
    from fastmob.data.datasets.nyc_boundaries import nyc_boundaries

    monkeypatch.setitem(__import__("sys").modules, "geopandas", None)

    with pytest.raises(ImportError, match=r"fastmob\[geo\]"):
        nyc_boundaries().prepare(["nybb.shp"])


@pytest.mark.parametrize(
    ("args", "kwargs", "message"),
    [
        ((1,), {}, "`name` must be a string"),
        (("foursquare_nyc",), {"drop_columns": 1}, "`drop_columns` must be a boolean"),
        (("foursquare_nyc",), {"auth": ("a",)}, "length 2"),
        (("foursquare_nyc",), {"auth": ("a", 2)}, "pair of strings"),
        (("foursquare_nyc",), {"show_progress": None}, "`show_progress` must be a boolean"),
        (("no_such_dataset",), {}, "Dataset name not found"),
        (("taxi_san_francisco",), {}, "`auth` should be a pair"),
    ],
)
def test_arguments_are_checked_before_any_download(server, args, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_dataset(*args, **kwargs)

    assert server.requests == []


def test_a_missing_dependency_of_a_builder_is_not_reported_as_an_unknown_dataset(monkeypatch) -> None:
    def import_module(name, package=None):
        raise ModuleNotFoundError("No module named 'extra'", name="extra")

    monkeypatch.setattr(load.importlib, "import_module", import_module)

    with pytest.raises(ModuleNotFoundError, match="extra"):
        load_dataset("foursquare_nyc")


def test_list_datasets_filters_by_type() -> None:
    assert list_datasets() == NAMES
    assert list_datasets(data_types="shape") == ["nyc_boundaries"]
    assert list_datasets(data_types=["flow", "shape"]) == ["flow_foursquare_nyc", "nyc_boundaries"]
    details = list_datasets(details=True)
    assert list(details) == NAMES and details["nyc_boundaries"]["data_type"] == "shape"
    with pytest.raises(ValueError, match="`details`"):
        list_datasets(details="yes")
    with pytest.raises(ValueError, match="`data_types`"):
        list_datasets(data_types=[1])


def test_get_dataset_info_of_an_unknown_name(capsys) -> None:
    assert get_dataset_info("no_such_dataset") == -1
    assert "Missing .json file" in capsys.readouterr().out


def test_cache_directory_and_file_names(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(load.Path, "home", classmethod(lambda cls: tmp_path))

    assert load._home_cache_dir() == tmp_path / ".cache" / "fastmob_data"
    assert load._download_file_name("https://host/a/b.csv?x=1") == "b.csv"
    bare = "https://host/"
    assert load._download_file_name(bare) == hashlib.sha256(bare.encode()).hexdigest()


def test_a_python_without_the_tar_filter_refuses_tar_downloads(monkeypatch, tmp_path) -> None:
    monkeypatch.delattr(load.tarfile, "data_filter")

    with pytest.raises(RuntimeError, match="safely"):
        load._extract_tar(tmp_path / "x.tar", tmp_path / "out")


def test_a_frame_returned_by_a_builder_keeps_its_rows(server, monkeypatch) -> None:
    server.content = b"POST_ID\n1\n2\n"

    assert pd.Series(load_dataset("parking_san_francisco", drop_columns=True)["POST_ID"].to_pylist()).tolist() == [1, 2]
