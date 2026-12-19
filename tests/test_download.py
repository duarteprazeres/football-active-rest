"""Tests of the download without a network: the server is simulated (before, `download_match` could return [] and nothing failed)."""
import urllib.error

import pytest

from football_active_rest import download
from football_active_rest.config import Paths


# HELPER FUNCTION: fake HTTP response with a fixed body (supports `with` and `read`, like urlopen).
class _Resp:
    def __init__(self, body: bytes):
        self._body, self._pos = body, 0

    def read(self, n=-1):
        chunk = self._body[self._pos :] if n < 0 else self._body[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# TEST: a good download writes the file; the temporary `.part` is not left behind.
def test_fetch_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout: _Resp(b"hello"))
    dest = tmp_path / "a" / "f.csv"
    download._fetch("http://x", dest)
    assert dest.read_bytes() == b"hello" and not list(tmp_path.rglob("*.part"))


# TEST: empty body (what the LFS server returns for small files) and an unresolved LFS pointer raise an error.
@pytest.mark.parametrize("body", [b"", b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 9\n"])
def test_fetch_rejects_empty_and_lfs_pointer(tmp_path, monkeypatch, body):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda url, timeout: _Resp(body))
    with pytest.raises(RuntimeError):
        download._fetch("http://x", tmp_path / "f")
    assert not (tmp_path / "f").exists()


# TEST: transient network failures are retried; permanent failures end in an error.
def test_fetch_retries_then_succeeds_or_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(url, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("boom")
        return _Resp(b"ok")

    monkeypatch.setattr(download.urllib.request, "urlopen", flaky)
    download._fetch("http://x", tmp_path / "f")
    assert calls["n"] == 3 and (tmp_path / "f").read_bytes() == b"ok"

    def always(url, timeout):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(download.urllib.request, "urlopen", always)
    with pytest.raises(urllib.error.URLError):
        download._fetch("http://x", tmp_path / "g")


# TEST (audit): download_match returns the 4 right files, uses the LFS server ONLY for the tracking,
#        and does not download again what already exists.
def test_download_match_hosts_and_skip(tmp_path, monkeypatch):
    urls = []

    def fake_fetch(url, dest, attempts=3):
        urls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"data")

    monkeypatch.setattr(download, "_fetch", fake_fetch)
    paths = Paths(root=tmp_path)
    files = download.download_match(7, paths)
    assert [f.name for f in files] == [f"7_{n}" for n in download.MATCH_FILES] and all(f.exists() for f in files)
    media = [u for u in urls if "media.githubusercontent" in u]
    assert len(media) == 1 and media[0].endswith("7_tracking_extrapolated.jsonl")
    assert all("raw.githubusercontent" in u for u in urls if u not in media)
    urls.clear()
    download.download_match(7, paths)
    assert urls == []  # they already existed: nothing to download
