import hashlib

import pytest

from src.common.download import DownloadError, download, verify_file

DATA = b"abc" * 1000


@pytest.fixture
def src(tmp_path):
    p = tmp_path / "src.bin"
    p.write_bytes(DATA)
    return p.as_uri()


def test_match_with_md5_and_sha256(tmp_path, src):
    out = tmp_path / "o" / "a.bin"
    download(src, out, expected_bytes=len(DATA), md5=hashlib.md5(DATA).hexdigest())
    assert out.read_bytes() == DATA and not out.with_name("a.bin.part").exists()
    out2 = tmp_path / "b.bin"
    download(src, out2, sha256=hashlib.sha256(DATA).hexdigest())
    assert verify_file(out2, len(DATA), sha256=hashlib.sha256(DATA).hexdigest())


def test_checksum_mismatch_leaves_no_file(tmp_path, src):
    out = tmp_path / "a.bin"
    with pytest.raises(DownloadError, match="does not match"):
        download(src, out, md5="0" * 32)
    assert not out.exists() and not (tmp_path / "a.bin.part").exists()


def test_size_mismatch_and_cap(tmp_path, src):
    out = tmp_path / "a.bin"
    with pytest.raises(DownloadError, match="expected"):
        download(src, out, expected_bytes=len(DATA) + 1)
    with pytest.raises(DownloadError, match="maximum"):
        download(src, out, max_bytes=100)
    assert not out.exists() and not (tmp_path / "a.bin.part").exists()


def test_provenance_log_is_optional(tmp_path, src, monkeypatch):
    log = tmp_path / "log.tsv"
    download(src, tmp_path / "a.bin")
    assert not log.exists()
    monkeypatch.setenv("DOWNLOAD_LOG_FILE", str(log))
    download(src, tmp_path / "b.bin", md5=hashlib.md5(DATA).hexdigest())
    assert str(len(DATA)) in log.read_text()
