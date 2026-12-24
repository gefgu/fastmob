"""Downloaded archives must not write outside their extraction directory."""

from __future__ import annotations

import io
import tarfile
import zipfile

import pytest
from fastmob.data.load import _fastmob_downloader

pytestmark = pytest.mark.skipif(not hasattr(tarfile, "data_filter"), reason="tarfile has no extraction filters")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    directory = tmp_path / "fastmob_data"
    directory.mkdir()
    return directory


def _add_file(archive: tarfile.TarFile, name: str) -> None:
    member = tarfile.TarInfo(name)
    member.size = 1
    archive.addfile(member, io.BytesIO(b"x"))


def _symlink(archive: tarfile.TarFile, name: str) -> None:
    member = tarfile.TarInfo(name)
    member.type = tarfile.SYMTYPE
    member.linkname = "../../.."
    archive.addfile(member)


@pytest.mark.parametrize(("add", "name"), [(_add_file, "../../escaped"), (_symlink, "link")])
def test_tar_member_leaving_the_directory_is_refused(cache, tmp_path, add, name):
    # The downloader takes the cached file instead of the URL.
    with tarfile.open(cache / "data.tar.gz", "w:gz") as archive:
        _add_file(archive, "first")
        add(archive, name)

    for _ in range(2):  # A refused archive must not leave a half-extracted directory that is then served.
        with pytest.raises(tarfile.TarError):
            _fastmob_downloader("https://example.org/data.tar.gz", None, "tar")
    assert not list(tmp_path.rglob("escaped"))


def test_tar_files_are_extracted(cache):
    with tarfile.open(cache / "data.tar.gz", "w:gz") as archive:
        _add_file(archive, "folder/first")

    paths = _fastmob_downloader("https://example.org/data.tar.gz", None, "tar")

    assert [path.rsplit("data.tar.gz_untarred/", 1)[1] for path in paths] == ["folder/first"]


def test_zip_member_stays_inside_the_directory(cache, tmp_path):
    with zipfile.ZipFile(cache / "data.zip", "w") as archive:
        archive.writestr("../../escaped", "x")

    paths = _fastmob_downloader("https://example.org/data.zip", None, "zip")

    assert [path.rsplit("data_unzipped/", 1)[1] for path in paths] == ["escaped"]
    assert not (tmp_path / "escaped").exists()
