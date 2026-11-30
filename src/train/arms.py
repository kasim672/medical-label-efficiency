"""Augmentation arms 1 to 4 of hypothesis H4 (protocol section 11).

Arm 1: real labelled subset only, uniform sampling, no augmentation.
Arm 2: real subset with a class-balanced sampler (oversampling of real images), no augmentation.
Arm 3: real subset with the classical augmentation of section 6 only.
Arm 4: real subset plus label-fair synthetic images (regime G1) for the minority classes, uniform sampling,
       no classical augmentation.

Arms 1, 2 and 4 use no classical augmentation so that arm 4 against arm 2 differs only in the source of the extra
minority-class images (generated against repeated real ones). This reading of the protocol is recorded as
amendment A10. Synthetic images only enter the training split. Validation and test images are never wrapped.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from torch.utils.data import Dataset, Subset

from src.generative.augment import (AugmentedTrainSet, SyntheticBank, class_counts, minority_classes,
                                    synthetic_targets)

ARM_NAMES = {1: "real_only", 2: "class_balanced_sampler", 3: "classical_augmentation", 4: "synthetic_g1"}


class LeakageError(ValueError):
    """A synthetic bank contains, or claims to come from, validation or test data."""


@dataclass(frozen=True)
class ArmPlan:
    arm: int
    name: str
    n_real: int
    n_synthetic: int
    minority: tuple
    synthetic_per_class: dict
    classical_augmentation: bool
    sampler: str            # "uniform" or "class_balanced"
    needs_bank: bool

    def as_dict(self) -> dict:
        return asdict(self)


def indices_sha256(indices: Sequence[int]) -> str:
    return hashlib.sha256(np.asarray(sorted(int(i) for i in indices), dtype=np.int64).tobytes()).hexdigest()


def image_hashes(images: np.ndarray) -> set:
    return {hashlib.sha1(np.ascontiguousarray(images[i]).tobytes()).hexdigest() for i in range(len(images))}


def plan_arm(arm: int, subset_labels: np.ndarray, n_classes: int, max_ratio: float = 5.0) -> ArmPlan:
    """Describe one arm for a labelled subset. The synthetic counts follow ``synthetic_targets``."""
    if arm not in ARM_NAMES:
        raise ValueError(f"arm must be one of {sorted(ARM_NAMES)}, got {arm!r}")
    counts = class_counts(subset_labels, n_classes)
    minority = minority_classes(counts)
    targets = synthetic_targets(counts, minority, max_ratio) if arm == 4 else {}
    return ArmPlan(arm, ARM_NAMES[arm], int(len(subset_labels)), int(sum(targets.values())), tuple(minority),
                   targets, arm == 3, "class_balanced" if arm == 2 else "uniform", arm == 4)


def class_balanced_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Sampling weight 1 / n_c per image, so that every class is drawn equally often in expectation."""
    counts = np.maximum(class_counts(labels, n_classes), 1).astype(np.float64)
    return 1.0 / counts[np.asarray(labels, dtype=np.int64)]


def check_bank_clean(bank: SyntheticBank, forbidden: dict[str, np.ndarray]) -> None:
    """Refuse a bank that declares a non-train origin or holds a pixel-identical copy of a validation or test image.

    ``forbidden`` maps a split name to its image array (N x H x W x 3, uint8) at the bank resolution.
    """
    src = bank.source or {}
    for key in ("split", "source_split", "real_split"):
        if key in src and src[key] != "train":
            raise LeakageError(f"bank declares {key}={src[key]!r}; only train-split provenance is allowed")
    if len(bank.images) != len(bank.labels):
        raise LeakageError("bank images and labels differ in length")
    if len(bank.images) == 0:
        return
    bank_hashes = image_hashes(bank.images)
    for split, imgs in forbidden.items():
        if bank_hashes & image_hashes(imgs):
            raise LeakageError(f"bank contains an image that is identical to a {split} image")


def validate_bank_content(bank: SyntheticBank, plan: ArmPlan) -> None:
    """The bank must hold only minority classes, at most the planned count per class."""
    if len(bank.labels) == 0:
        return
    got = {int(c): int(n) for c, n in zip(*np.unique(bank.labels, return_counts=True))}
    for c, n in got.items():
        if c not in plan.synthetic_per_class:
            raise ValueError(f"bank has images of class {c}, which is not a minority class of this subset")
        if n > plan.synthetic_per_class[c]:
            raise ValueError(f"bank has {n} images of class {c}; the protocol allows at most "
                             f"{plan.synthetic_per_class[c]}")


def expected_provenance(dataset: str, fraction: float, seed: int, train_indices: Sequence[int]) -> dict:
    return {"dataset": dataset, "fraction": float(fraction), "seed": int(seed), "regime": "G1",
            "subset_sha256": indices_sha256(train_indices)}


def build_arm_train_set(plan: ArmPlan, base_train: Dataset, indices: Sequence[int], labels_full: np.ndarray,
                        n_classes: int, plain_transform: Callable, aug_transform: Callable,
                        bank: Optional[SyntheticBank] = None, expected: Optional[dict] = None,
                        forbidden: Optional[dict] = None) -> tuple[Dataset, np.ndarray, Optional[np.ndarray]]:
    """Return ``(train_set, train_labels, sample_weights)`` for one arm.

    ``base_train`` is the 64 x 64 train split without transform. ``labels_full`` are its labels.
    """
    if getattr(base_train, "split", None) != "train":
        raise ValueError(f"training sets are built from the train split only, got {getattr(base_train, 'split', None)!r}")
    idx = np.asarray(indices, dtype=np.int64)
    real_labels = np.asarray(labels_full)[idx]
    tf = aug_transform if plan.classical_augmentation else plain_transform
    base_train = copy.copy(base_train)   # do not change the caller's dataset
    base_train.transform = tf
    weights = class_balanced_weights(real_labels, n_classes) if plan.sampler == "class_balanced" else None
    if not plan.needs_bank:
        return Subset(base_train, idx.tolist()), real_labels, weights
    if bank is None:
        raise ValueError("arm 4 needs a synthetic bank")
    check_bank_clean(bank, forbidden or {})
    validate_bank_content(bank, plan)
    ds = AugmentedTrainSet(base_train, idx, bank, size=bank.images.shape[1], transform=tf, expected_subset=expected)
    return ds, np.concatenate([real_labels, bank.labels.astype(np.int64)]), None
