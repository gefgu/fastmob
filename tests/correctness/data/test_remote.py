"""The cache directory and the ranged HTTP reads of the public-dataset loaders, against an in-memory server."""

from __future__ import annotations

import io
import zipfile
from email.message import Message

import pytest
from fastmob.data import _remote


@pytest.fixture()
def serve(monkeypatch):
    """Serve ``content`` with or without range support; returns the list of ranges asked for."""

    def start(content: bytes, *, ranges: bool = True) -> list[str]:
        asked: list[str] = []

        def urlopen(request):
            if request.get_method() == "HEAD":
                response = io.BytesIO()
                response.headers = Message()
                if ranges:
                    response.headers["Accept-Ranges"] = "bytes"
                response.headers["Content-Length"] = str(len(content))
                return response
            asked.append(request.get_header("Range"))
            first, last = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            return io.BytesIO(content[first : last + 1])

        monkeypatch.setattr(_remote.urllib.request, "urlopen", urlopen)
        return asked

    return start


def test_reads_ask_only_for_the_bytes_wanted(serve) -> None:
    asked = serve(b"0123456789")
    file = _remote.HttpRangeFile("https://host/file")

    assert (file.size, file.tell(), file.seekable(), file.readable()) == (10, 0, True, True)
    assert file.read(3) == b"012"
    assert file.seek(2, 1) == 5
    assert file.read(2) == b"56"
    assert file.seek(-3, 2) == 7
    assert file.read() == b"789"
    assert file.read(4) == b""
    assert asked == ["bytes=0-2", "bytes=5-6", "bytes=7-9"]
    assert file.bytes_read == 8


def test_one_member_of_a_zip_is_read_without_the_others(serve) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("big", bytes(500_000))
        archive.writestr("small", b"wanted")
    serve(buffer.getvalue())
    file = _remote.HttpRangeFile("https://host/archive.zip")

    with zipfile.ZipFile(file) as archive:
        assert archive.read("small") == b"wanted"

    assert file.bytes_read < 10_000


def test_a_server_without_ranges_is_refused(serve) -> None:
    serve(b"abc", ranges=False)

    with pytest.raises(OSError, match="partial downloads"):
        _remote.HttpRangeFile("https://host/file")


def test_the_default_cache_is_in_the_temporary_directory(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(_remote.tempfile, "gettempdir", lambda: str(tmp_path))

    path = _remote.temp_cache_dir("demo")

    assert path == tmp_path / "fastmob_data" / "demo" and path.is_dir()
