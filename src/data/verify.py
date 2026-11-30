"""Integrity report for the downloaded npz files: MD5, shapes, counts per split and class, duplicates.

Usage (224 files need up to 1.1 GB of RAM; run under the heavy-RAM lock):
    flock -w 1800 /tmp/s2_heavy.lock choom -n 900 -- python -m src.data.verify --root data
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from src.data.medmnist_data import EXPECTED_COUNTS, SPLITS, class_names, load_labels, prepare_cache, raw_path


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def class_counts(labels: np.ndarray, n_classes: int) -> list[int]:
    return np.bincount(labels, minlength=n_classes).tolist()


def exact_duplicates(name: str, size: int, root: str | Path) -> dict:
    """Count byte-identical images within and across splits (hash of the raw pixel array)."""
    seen: dict[str, list[tuple[str, int]]] = {}
    for split in SPLITS:
        cache = Path(root) / "cache" / f"{name}_{size}_{split}_images.npy"
        imgs = np.load(cache, mmap_mode="r")
        for i in range(len(imgs)):
            key = hashlib.md5(np.ascontiguousarray(imgs[i]).tobytes()).hexdigest()
            seen.setdefault(key, []).append((split, i))
    groups = [g for g in seen.values() if len(g) > 1]
    cross = [g for g in groups if len({s for s, _ in g}) > 1]
    return {"duplicate_groups": len(groups), "groups_spanning_splits": len(cross),
            "extra_copies": int(sum(len(g) - 1 for g in groups))}


def verify(name: str, size: int, root: str | Path, cfg: dict, with_duplicates: bool) -> dict:
    spec = cfg["datasets"][name]["files"][str(size)]
    path = raw_path(name, size, root)
    report: dict = {"dataset": name, "size": size, "file": path.name}
    report["bytes"] = path.stat().st_size
    report["bytes_expected"] = spec["bytes"]
    report["md5_ok"] = md5_of(path) == spec["md5"]
    prepare_cache(name, size, root)
    n_classes = len(class_names(name))
    expected = EXPECTED_COUNTS[name]
    per_split = {}
    for split in SPLITS:
        imgs = np.load(Path(root) / "cache" / f"{name}_{size}_{split}_images.npy", mmap_mode="r")
        labels = load_labels(name, split, size, root)
        per_split[split] = {
            "n": int(len(labels)), "n_expected": expected[split],
            "image_shape": list(imgs.shape[1:]), "dtype": str(imgs.dtype),
            "class_counts": class_counts(labels, n_classes),
            "label_min_max": [int(labels.min()), int(labels.max())],
        }
    report["splits"] = per_split
    report["counts_match_official"] = all(per_split[s]["n"] == expected[s] for s in SPLITS)
    if with_duplicates:
        report["exact_duplicates"] = exact_duplicates(name, size, root)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--sizes", nargs="+", type=int, default=[64, 224])
    ap.add_argument("--datasets", nargs="+", default=["retinamnist", "dermamnist"])
    ap.add_argument("--no-duplicates", action="store_true")
    ap.add_argument("--out", default="data/verification_report.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    reports = []
    for name in a.datasets:
        for size in a.sizes:
            if not raw_path(name, size, a.root).exists():
                print(f"skip {name} {size}: file missing")
                continue
            rep = verify(name, size, a.root, cfg, not a.no_duplicates)
            reports.append(rep)
            print(json.dumps(rep))
    Path(a.out).write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
