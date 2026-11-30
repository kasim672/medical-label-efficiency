"""Per-class FID and KID with torchmetrics.

torchmetrics uses the torch-fidelity Inception-v3 (2015-12-05) weights,
``weights-inception-2015-12-05-6726825d.pth`` (95.6 MB, cached in
``~/.cache/torch/hub/checkpoints``). Inputs are uint8 images in [0, 255].

Caveat: FID needs more samples than the feature dimension to give a full-rank
covariance (2048 for the default feature). Minority classes in these datasets
have far fewer real images, so per-class FID values are biased upward and are
comparable only between runs that use the same real and generated counts.
KID is unbiased and is the primary per-class number when n is small.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def _to_uint8_nchw(images: np.ndarray | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(images)
    if t.ndim != 4:
        raise ValueError("expected a 4-D array")
    if t.shape[-1] == 3:  # NHWC -> NCHW
        t = t.permute(0, 3, 1, 2)
    if t.dtype != torch.uint8:
        raise ValueError("images must be uint8 in [0, 255]")
    return t.contiguous()


def _feed(metric, imgs: torch.Tensor, real: bool, device: torch.device, batch_size: int) -> None:
    for (b,) in DataLoader(TensorDataset(imgs), batch_size=batch_size, num_workers=0):
        metric.update(b.to(device), real=real)


def fid_kid(
    real: np.ndarray | torch.Tensor,
    fake: np.ndarray | torch.Tensor,
    device: Optional[torch.device] = None,
    feature: int | torch.nn.Module = 2048,
    kid_subset_size: int = 100,
    kid_subsets: int = 50,
    batch_size: int = 64,
) -> dict:
    """FID and KID (mean, std) between two uint8 image sets."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real, fake = _to_uint8_nchw(real), _to_uint8_nchw(fake)
    n_r, n_f = len(real), len(fake)
    out: dict = {"n_real": n_r, "n_fake": n_f}
    if n_r < 2 or n_f < 2:
        raise ValueError("need at least 2 real and 2 generated images")
    dim = feature if isinstance(feature, int) else None
    if dim is not None and min(n_r, n_f) <= dim:
        warnings.warn(f"n={min(n_r, n_f)} <= feature dim {dim}: FID is biased, prefer KID", stacklevel=2)
    fid = FrechetInceptionDistance(feature=feature, normalize=False).to(device)
    _feed(fid, real, True, device, batch_size)
    _feed(fid, fake, False, device, batch_size)
    out["fid"] = float(fid.compute())
    del fid
    sub = min(kid_subset_size, n_r, n_f)
    kid = KernelInceptionDistance(feature=feature, subsets=kid_subsets, subset_size=sub, normalize=False).to(device)
    _feed(kid, real, True, device, batch_size)
    _feed(kid, fake, False, device, batch_size)
    mean, std = kid.compute()
    out.update({"kid_mean": float(mean), "kid_std": float(std), "kid_subset_size": sub})
    return out


def per_class_fid_kid(
    real_images: np.ndarray,
    real_labels: np.ndarray,
    fake_images: np.ndarray,
    fake_labels: np.ndarray,
    classes: Optional[list[int]] = None,
    **kwargs,
) -> dict[int, dict]:
    """Run ``fid_kid`` for each class. Classes with fewer than 2 images on either side are skipped."""
    classes = classes if classes is not None else sorted(set(np.unique(fake_labels).tolist()))
    results: dict[int, dict] = {}
    for c in classes:
        r, f = real_images[real_labels == c], fake_images[fake_labels == c]
        if len(r) < 2 or len(f) < 2:
            results[int(c)] = {"n_real": int(len(r)), "n_fake": int(len(f)), "skipped": "fewer than 2 images"}
            continue
        results[int(c)] = fid_kid(r, f, **kwargs)
    return results
