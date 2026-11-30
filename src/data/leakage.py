"""Estimate lesion-level overlap that an image-level random split of HAM10000 would produce.

MedMNIST does not ship image or lesion identifiers, so the real DermaMNIST split cannot be matched to
lesions here. This module reports (a) lesion statistics from the HAM10000 metadata table and (b) a
simulation: assign each image to train/val/test with probabilities 0.7/0.1/0.2 independently of lesion
and count test and validation images whose lesion also has an image in train.

Usage: python -m src.data.leakage --metadata data/external/HAM10000_metadata.tab --out data/leakage_ham10000.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DX_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # DermaMNIST label order 0..6


def lesion_statistics(meta: pd.DataFrame) -> dict:
    per_lesion = meta.groupby("lesion_id").size()
    multi = per_lesion[per_lesion > 1]
    dx_per_lesion = meta.groupby("lesion_id")["dx"].nunique()
    return {
        "n_images": int(len(meta)),
        "n_unique_lesions": int(per_lesion.size),
        "n_lesions_with_multiple_images": int(multi.size),
        "n_images_in_multi_image_lesions": int(multi.sum()),
        "share_images_in_multi_image_lesions": float(multi.sum() / len(meta)),
        "max_images_per_lesion": int(per_lesion.max()),
        "lesions_with_conflicting_dx": int((dx_per_lesion > 1).sum()),
        "images_per_class": {d: int((meta["dx"] == d).sum()) for d in DX_ORDER},
        "lesions_per_class": {d: int(meta[meta["dx"] == d]["lesion_id"].nunique()) for d in DX_ORDER},
    }


def simulate_image_level_split(meta: pd.DataFrame, n_draws: int = 200, seed: int = 0,
                               probs: tuple = (0.7, 0.1, 0.2)) -> dict:
    lesion_codes = pd.factorize(meta["lesion_id"])[0]
    n_les = lesion_codes.max() + 1
    rng = np.random.default_rng(seed)
    shares = {"val": [], "test": []}
    for _ in range(n_draws):
        split = rng.choice(3, size=len(meta), p=probs)  # 0 train, 1 val, 2 test
        in_train = np.zeros(n_les, dtype=bool)
        in_train[lesion_codes[split == 0]] = True
        for key, code in (("val", 1), ("test", 2)):
            mask = split == code
            shares[key].append(float(in_train[lesion_codes[mask]].mean()))
    return {
        "n_draws": n_draws, "probs_train_val_test": list(probs),
        "share_of_test_images_with_lesion_in_train_mean": float(np.mean(shares["test"])),
        "share_of_test_images_with_lesion_in_train_std": float(np.std(shares["test"])),
        "share_of_val_images_with_lesion_in_train_mean": float(np.mean(shares["val"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/external/HAM10000_metadata.tab")
    ap.add_argument("--out", default="data/leakage_ham10000.json")
    a = ap.parse_args()
    meta = pd.read_csv(a.metadata, sep="\t")
    result = {"lesion_statistics": lesion_statistics(meta), "random_image_split_simulation": simulate_image_level_split(meta)}
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
