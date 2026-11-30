"""Small checked downloader: streams to a .part file, verifies size and checksum, renames atomically.

The environment variable DOWNLOAD_LOG_FILE, when set, names a local file to which one tab-separated
provenance line (UTC time, URL, output path, bytes, checksum) is appended after each successful download.
No logging happens by default.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_USER_AGENT = "curl/8.5.0"
LOG_ENV = "DOWNLOAD_LOG_FILE"
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a download fails, exceeds the size cap or does not match the expected size or checksum."""


def file_digest(path: Path, algorithm: str = "md5") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _algorithm(md5: str | None, sha256: str | None) -> tuple[str | None, str | None]:
    if md5 and sha256:
        raise ValueError("give either md5 or sha256, not both")
    if md5:
        return "md5", md5.lower()
    if sha256:
        return "sha256", sha256.lower()
    return None, None


def verify_file(path: Path, expected_bytes: int | None = None, md5: str | None = None,
                sha256: str | None = None) -> bool:
    """Return True if the file exists and matches every given expectation."""
    path = Path(path)
    if not path.is_file():
        return False
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        return False
    algo, want = _algorithm(md5, sha256)
    return algo is None or file_digest(path, algo) == want


def download(url: str, out: Path, *, expected_bytes: int | None = None, md5: str | None = None,
             sha256: str | None = None, max_bytes: int | None = None,
             user_agent: str = DEFAULT_USER_AGENT, timeout: float = 120.0) -> Path:
    """Download url to out. The target appears only after every check has passed."""
    out = Path(out)
    algo, want = _algorithm(md5, sha256)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    hasher = hashlib.new(algo) if algo else None
    got = 0
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                got += len(chunk)
                if max_bytes is not None and got > max_bytes:
                    raise DownloadError(f"{url}: more than the maximum of {max_bytes} bytes")
                if hasher:
                    hasher.update(chunk)
                f.write(chunk)
        if expected_bytes is not None and got != expected_bytes:
            raise DownloadError(f"{url}: received {got} bytes, expected {expected_bytes}")
        digest = hasher.hexdigest() if hasher else None
        if hasher and digest != want:
            raise DownloadError(f"{url}: {algo} {digest} does not match the expected {want}")
    except DownloadError:
        part.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{url}: {exc}") from exc
    os.replace(part, out)
    log = os.environ.get(LOG_ENV)
    if log:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log, "a", encoding="utf-8") as lf:
            lf.write(f"{stamp}\t{url}\t{out}\t{got}\t{algo or 'none'}:{digest or ''}\n")
    return out
