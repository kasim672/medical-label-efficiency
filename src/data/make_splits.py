"""Write the committed nested stratified label subsets to data/splits/.

Labels come from the train split of the 64x64 npz (labels are identical across image sizes;
``verify`` checks this). Usage: python -m src.data.make_splits --root data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.medmnist_data import class_names, load_labels, make_label_subsets, splits_path, subset_class_counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--datasets", nargs="+", default=["retinamnist", "dermamnist"])
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()
    summary = {}
    for name in a.datasets:
        labels = load_labels(name, "train", a.size, a.root)
        out = splits_path(name, a.root)
        subsets = make_label_subsets(labels, save_path=out)
        n_cls = len(class_names(name))
        summary[name] = {
            seed: {f: subset_class_counts(labels, idx, n_cls) for f, idx in per.items()}
            for seed, per in subsets.items()
        }
        print(name, "train class counts", np.bincount(labels, minlength=n_cls).tolist(), "->", out)
        for seed, per in summary[name].items():
            print(" ", seed, {f: (sum(c), c) for f, c in per.items() if f in ("0.01", "0.05")})
        counts_path = Path(a.root) / "splits" / f"{name}_subset_class_counts.json"
        counts_path.write_text(json.dumps(summary[name], indent=1))


if __name__ == "__main__":
    main()
