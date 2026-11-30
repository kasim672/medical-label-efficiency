"""Dataset, subset and validation-policy helpers shared by the probe and fine-tuning drivers."""
from __future__ import annotations

import numpy as np
import yaml
from pathlib import Path

from src.data.medmnist_data import (get_dataset, load_labels, load_label_subsets, make_label_subsets,
                                    splits_path)


def protocol(path: str | Path = "configs/protocol.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def train_subset_indices(dataset: str, fraction: float, seed: int, root: str = "data") -> np.ndarray:
    """Indices into the official train split from the committed nested subsets (created if missing)."""
    path = splits_path(dataset, root)
    if not path.exists():
        make_label_subsets(load_labels(dataset, "train", 224, root), save_path=path)
    subsets = load_label_subsets(path)
    return np.asarray(subsets[f"seed_{seed}"][f"{fraction:g}"], dtype=np.int64)


def val_subset_indices(val_labels: np.ndarray, fraction: float, seed: int, policy: str) -> np.ndarray:
    if policy == "full" or fraction >= 1.0:
        return np.arange(len(val_labels))
    sub = make_label_subsets(val_labels, fractions=(fraction,), seeds=(seed,))
    return np.asarray(sub[f"seed_{seed}"][f"{fraction:g}"], dtype=np.int64)


def class_counts(labels: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(np.asarray(labels), minlength=n_classes)
