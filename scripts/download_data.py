#!/usr/bin/env python3
"""Download the MedMNIST+ npz files listed in configs/data.yaml and verify their size and MD5 values.

Downloads use src/common/download.py (streaming to a .part file, size cap from
download_budget_bytes, size and MD5 check, atomic rename). A file that fails is retried up to 3 times.

Usage: python scripts/download_data.py [--sizes 224 64] [--datasets retinamnist dermamnist]
"""
import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.common.download import DownloadError, download, verify_file  # noqa: E402

MAX_ATTEMPTS = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "data.yaml"))
    ap.add_argument("--sizes", nargs="+", default=None, help="default: every size listed under 'files' in the config")
    ap.add_argument("--datasets", nargs="+", default=["retinamnist", "dermamnist"])
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    raw = REPO / cfg["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    cap = int(cfg["download_budget_bytes"])
    status = 0
    for name in a.datasets:
        files = cfg["datasets"][name]["files"]
        extra = cfg.get("deferred_files", {}).get(name, {})
        for size in (a.sizes or list(files)):
            spec = files.get(size) or extra.get(size)
            if spec is None:
                print(f"no entry for {name} size {size} in the config")
                status = 1
                continue
            out = raw / spec["name"]
            if verify_file(out, spec["bytes"], md5=spec["md5"]):
                print(f"present and verified: {out.name}")
                continue
            url = f"https://zenodo.org/api/records/{cfg['zenodo_record']}/files/{spec['name']}/content"
            ok = False
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    download(url, out, expected_bytes=spec["bytes"], md5=spec["md5"], max_bytes=cap)
                    ok = True
                    break
                except DownloadError as exc:
                    print(f"attempt {attempt}: {spec['name']} failed: {exc}")
            print(f"md5 ok {spec['name']}" if ok else f"FAILED {spec['name']}")
            status = status or (0 if ok else 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
