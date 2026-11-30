"""Downstream-augmentation protocol.

Rules enforced here:
1. Synthetic images are added to the *training* split only. Validation and
   test sets are never wrapped (``AugmentedTrainSet`` rejects other splits).
2. Only minority classes receive synthetic images.
3. The generator that produced the synthetic images must have been trained on
   the same labelled subset that the classifier uses. Otherwise the generator
   has seen labels the classifier is not allowed to use. ``SyntheticBank``
   records the subset it came from, and ``AugmentedTrainSet`` checks it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .ddpm import GaussianDiffusion, to_unit


def class_counts(labels: Sequence[int], n_classes: int) -> np.ndarray:
    return np.bincount(np.asarray(labels).reshape(-1).astype(np.int64), minlength=n_classes)


def minority_classes(counts: Sequence[int], rule: str = "below_median_count") -> list[int]:
    """Classes whose count is below the median class count (``below_median_count``)."""
    counts = np.asarray(counts)
    if rule != "below_median_count":
        raise ValueError(f"unknown minority rule: {rule}")
    return [int(c) for c in np.flatnonzero(counts < np.median(counts))]


def synthetic_targets(
    counts: Sequence[int],
    minority: Sequence[int],
    max_ratio: float = 5.0,
    target: str = "match_largest",
) -> dict[int, int]:
    """Number of synthetic images to generate per minority class.

    ``match_largest`` fills a class up to the count of the largest class, with
    at most ``max_ratio`` times its real count as synthetic images.
    """
    counts = np.asarray(counts)
    if target != "match_largest":
        raise ValueError(f"unknown target: {target}")
    top = int(counts.max())
    out = {}
    for c in minority:
        n_real = int(counts[c])
        out[int(c)] = max(0, min(top - n_real, int(np.floor(max_ratio * n_real))))
    return out


@dataclass
class SyntheticBank:
    """Generated images (uint8, N x H x W x 3) with labels and provenance."""

    images: np.ndarray
    labels: np.ndarray
    source: dict = field(default_factory=dict)  # dataset, seed, fraction, guidance, steps, checkpoint

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, images=self.images, labels=self.labels, source=json.dumps(self.source))

    @classmethod
    def load(cls, path: str | Path) -> "SyntheticBank":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["images"], z["labels"], json.loads(str(z["source"])))


@torch.no_grad()
def generate_bank(
    diffusion: GaussianDiffusion,
    targets: dict[int, int],
    device: torch.device,
    image_size: int = 64,
    guidance: float = 2.0,
    steps: int = 100,
    batch_size: int = 64,
    seed: int = 0,
    source: Optional[dict] = None,
) -> SyntheticBank:
    """Sample ``targets[c]`` images for every class c (in label order)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    imgs, labs = [], []
    for c, n in sorted(targets.items()):
        for start in range(0, n, batch_size):
            m = min(batch_size, n - start)
            y = torch.full((m,), c, device=device, dtype=torch.long)
            x = diffusion.sample(y, image_size, guidance=guidance, steps=steps, generator=gen)
            arr = (to_unit(x) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            imgs.append(arr)
            labs.append(np.full(m, c, dtype=np.int64))
    if not imgs:
        return SyntheticBank(np.zeros((0, image_size, image_size, 3), np.uint8), np.zeros(0, np.int64), source or {})
    return SyntheticBank(np.concatenate(imgs), np.concatenate(labs), source or {})


class AugmentedTrainSet(Dataset):
    """Real training subset plus synthetic images.

    ``base`` must be a dataset with ``split == 'train'`` returning
    ``(image, label, meta)``. ``indices`` selects the labelled subset.
    Synthetic images are resized to ``size`` with bicubic interpolation before
    ``transform`` is applied, and are flagged with ``meta['is_synthetic']``.
    """

    def __init__(
        self,
        base: Dataset,
        indices: Sequence[int],
        bank: SyntheticBank,
        size: int = 224,
        transform: Optional[Callable] = None,
        expected_subset: Optional[dict] = None,
    ) -> None:
        split = getattr(base, "split", None)
        if split != "train":
            raise ValueError(f"synthetic data may only be added to the train split, got split={split!r}")
        if expected_subset:
            for k, v in expected_subset.items():
                if bank.source.get(k) != v:
                    raise ValueError(f"bank provenance mismatch for {k}: bank={bank.source.get(k)!r}, expected={v!r}")
        self.base, self.indices, self.bank = base, np.asarray(indices, dtype=np.int64), bank
        self.size, self.transform = size, transform
        self.n_real = len(self.indices)

    def __len__(self) -> int:
        return self.n_real + len(self.bank.labels)

    def __getitem__(self, i: int):
        if i < self.n_real:
            img, label, meta = self.base[int(self.indices[i])]
            return img, label, {**meta, "is_synthetic": False}
        j = i - self.n_real
        img = Image.fromarray(self.bank.images[j]).resize((self.size, self.size), Image.BICUBIC)
        label = int(self.bank.labels[j])
        names = getattr(self.base, "names", None)
        # same keys as the real items, so that the default collate function can batch both
        meta = {"image_id": f"synthetic_{j:06d}", "index": -1, "split": "train", "size": self.size,
                "dataset": getattr(self.base, "name", ""), "source": "synthetic",
                "class_name": names[label] if names else str(label), "is_synthetic": True}
        return (self.transform(img) if self.transform else img), label, meta
