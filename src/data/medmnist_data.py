"""MedMNIST+ RetinaMNIST and DermaMNIST access and nested stratified label subsets.

Raw files are the official npz archives from Zenodo record 10519652 (see configs/data.yaml).
They are expected in ``<root>/raw``. Loading a full 224x224 npz split needs up to about
1.1 GB of RAM (DermaMNIST train). ``prepare_cache`` converts an npz once into per-split
``.npy`` files under ``<root>/cache`` so that ``get_dataset`` can memory-map them afterwards.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")
SIZES = (64, 128, 224)

# Class names as published in the MedMNIST v2 dataset metadata (medmnist.INFO).
_CLASS_NAMES = {
    "retinamnist": ["0", "1", "2", "3", "4"],
    "dermamnist": [
        "actinic keratoses and intraepithelial carcinoma",
        "basal cell carcinoma",
        "benign keratosis-like lesions",
        "dermatofibroma",
        "melanoma",
        "melanocytic nevi",
        "vascular lesions",
    ],
}
# Official split sizes (medmnist.INFO["n_samples"]).
EXPECTED_COUNTS = {
    "retinamnist": {"train": 1080, "val": 120, "test": 400},
    "dermamnist": {"train": 7007, "val": 1003, "test": 2005},
}
SOURCE = {"retinamnist": "DeepDRiD", "dermamnist": "HAM10000"}
LICENCE = {"retinamnist": "CC BY 4.0", "dermamnist": "CC BY-NC 4.0"}


def _check(name: str, split: Optional[str] = None, size: Optional[int] = None) -> None:
    if name not in _CLASS_NAMES:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(_CLASS_NAMES)}")
    if split is not None and split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if size is not None and size not in SIZES:
        raise ValueError(f"unsupported size {size}; expected one of {SIZES}")


def class_names(name: str) -> list[str]:
    """Return the class names of a dataset, in label order."""
    _check(name)
    return list(_CLASS_NAMES[name])


def raw_path(name: str, size: int, root: str | Path = "data") -> Path:
    return Path(root) / "raw" / f"{name}_{size}.npz"


def _cache_path(name: str, size: int, split: str, kind: str, root: str | Path) -> Path:
    return Path(root) / "cache" / f"{name}_{size}_{split}_{kind}.npy"


def prepare_cache(name: str, size: int, root: str | Path = "data") -> list[Path]:
    """Write per-split image and label ``.npy`` files from the raw npz. Run under the heavy-RAM lock."""
    _check(name, size=size)
    src = raw_path(name, size, root)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; run scripts/download_data.py")
    written = []
    with np.load(src) as npz:
        for split in SPLITS:
            for kind in ("images", "labels"):
                out = _cache_path(name, size, split, kind, root)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, npz[f"{split}_{kind}"])
                written.append(out)
    return written


def load_labels(name: str, split: str, size: int = 64, root: str | Path = "data") -> np.ndarray:
    """Return integer labels of shape (N,) without loading the image array."""
    _check(name, split, size)
    cached = _cache_path(name, size, split, "labels", root)
    if cached.exists():
        arr = np.load(cached)
    else:
        src = raw_path(name, size, root)
        if not src.exists():
            raise FileNotFoundError(f"{src} not found; run scripts/download_data.py")
        with np.load(src) as npz:
            arr = npz[f"{split}_labels"]
    return np.asarray(arr).reshape(-1).astype(np.int64)


def _load_images(name: str, split: str, size: int, root: str | Path) -> np.ndarray:
    cached = _cache_path(name, size, split, "images", root)
    if cached.exists():
        return np.load(cached, mmap_mode="r")
    src = raw_path(name, size, root)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; run scripts/download_data.py")
    with np.load(src) as npz:
        return npz[f"{split}_images"]


class MedMNISTDataset(Dataset):
    """Items are ``(image, label, meta)``; image is a PIL.Image unless ``transform`` converts it."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, name: str, split: str, size: int,
                 transform: Optional[Callable] = None) -> None:
        if len(images) != len(labels):
            raise ValueError(f"{len(images)} images but {len(labels)} labels")
        self.images, self.labels = images, np.asarray(labels).reshape(-1).astype(np.int64)
        self.name, self.split, self.size, self.transform = name, split, size, transform
        self.names = class_names(name)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        img = Image.fromarray(np.asarray(self.images[index]))
        label = int(self.labels[index])
        meta = {
            "image_id": f"{self.name}_{self.split}_{index:05d}",
            "index": int(index),
            "split": self.split,
            "size": self.size,
            "dataset": self.name,
            "source": SOURCE[self.name],
            "class_name": self.names[label],
        }
        if self.transform is not None:
            img = self.transform(img)
        return img, label, meta


def get_dataset(name: str, split: str, size: int = 224, root: str | Path = "data",
                transform: Optional[Callable] = None) -> MedMNISTDataset:
    """Return a torch Dataset for ``name`` in {'retinamnist', 'dermamnist'}."""
    _check(name, split, size)
    images = _load_images(name, split, size, root)
    labels = load_labels(name, split, size, root)
    return MedMNISTDataset(images, labels, name, split, size, transform)


# ----------------------------------------------------------------------------------------
# Nested stratified label subsets
# ----------------------------------------------------------------------------------------

def make_label_subsets(labels: Sequence[int], fractions: Sequence[float] = (0.01, 0.05, 0.10, 1.0),
                       seeds: Sequence[int] = (0, 1, 2),
                       save_path: Optional[str | Path] = None) -> dict:
    """Stratified label subsets, nested across fractions for each seed.

    For every seed, each class gets one random permutation of its indices. A fraction ``f`` takes
    the first ``max(1, round(f * n_class))`` indices of each class permutation, so a subset at a
    smaller fraction is contained in every subset at a larger fraction (same seed), and every class
    has at least one image. Returns ``{"seed_<s>": {"<fraction>": [indices...]}}`` with sorted indices.
    """
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    if labels.size == 0:
        raise ValueError("labels are empty")
    if any(not 0 < f <= 1 for f in fractions):
        raise ValueError("fractions must lie in (0, 1]")
    classes = np.unique(labels)
    out: dict = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perms = {int(c): rng.permutation(np.flatnonzero(labels == c)) for c in classes}
        per_fraction = {}
        for f in sorted(fractions):
            chosen = []
            for c, perm in perms.items():
                n = min(len(perm), max(1, int(np.floor(f * len(perm) + 0.5))))
                chosen.append(perm[:n])
            per_fraction[f"{f:g}"] = sorted(int(i) for i in np.concatenate(chosen))
        out[f"seed_{seed}"] = per_fraction
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_train": int(labels.size),
            "class_counts": {str(int(c)): int((labels == c).sum()) for c in classes},
            "rule": "per class: first max(1, round(fraction * class_count)) of a seeded permutation",
            "subsets": out,
        }
        save_path.write_text(json.dumps(payload, separators=(",", ":")))
    return out


def load_label_subsets(path: str | Path) -> dict:
    """Read a file written by ``make_label_subsets`` and return its ``subsets`` mapping."""
    return json.loads(Path(path).read_text())["subsets"]


def subset_class_counts(labels: Sequence[int], indices: Sequence[int], n_classes: int) -> list[int]:
    labels = np.asarray(labels).reshape(-1)
    return np.bincount(labels[np.asarray(indices, dtype=np.int64)], minlength=n_classes).tolist()


def splits_path(name: str, root: str | Path = "data") -> Path:
    return Path(root) / "splits" / f"{name}_train_label_subsets.json"
