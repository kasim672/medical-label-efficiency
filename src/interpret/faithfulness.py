"""Deletion and insertion faithfulness (Petsiuk et al., 2018) with the settings of protocol section 9.

The image is split into a grid of ``cell`` x ``cell`` pixel cells (14 x 14 cells of 16 px for 224 px inputs, 196
steps). Cells are ranked by pooled saliency.
- Deletion: cells are replaced in rank order by the dataset mean colour; the probability of the predicted class
  should fall quickly, so a low area is better.
- Insertion: starting from a Gaussian-blurred copy (sigma 8 px) cells are restored in rank order; a high area is better.
The reported quantity is the difference between the method and the mean of ``n_random`` random cell orders
(``deletion_minus_random``, ``insertion_minus_random``). Area is trapezoidal over the fraction of cells changed.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


def gaussian_blur(x: torch.Tensor, sigma: float = 8.0) -> torch.Tensor:
    """Separable Gaussian blur (kernel radius ceil(3 sigma)), size preserved. Reflect padding, or replicate
    padding when the image is smaller than the radius."""
    r = max(1, math.ceil(3.0 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    c = x.shape[1]
    mode = "reflect" if r < min(x.shape[-2:]) else "replicate"
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=mode), k1.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode=mode), k1.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _auc(y: torch.Tensor, x: torch.Tensor) -> float:
    return float(torch.trapezoid(y, x))


def _curves(model, x, base_del, base_ins, order, cell, n_cells, steps, target, chunk):
    h, w = x.shape[-2:]
    gh, gw = h // cell, w // cell
    fractions = torch.linspace(0, 1, steps + 1, device=x.device)
    counts = (fractions * n_cells).round().long()
    rank = torch.empty(n_cells, dtype=torch.long, device=x.device)
    rank[order] = torch.arange(n_cells, device=x.device)
    rank_px = F.interpolate(rank.reshape(1, 1, gh, gw).float(), scale_factor=cell, mode="nearest")
    changed = (rank_px < counts.view(-1, 1, 1, 1).float()).float()
    deleted = x * (1 - changed) + base_del * changed
    inserted = base_ins * (1 - changed) + x * changed

    def probs(images):
        return torch.cat([model(images[i:i + chunk]).float().softmax(1)[:, target] for i in range(0, len(images), chunk)])
    return fractions, probs(deleted), probs(inserted)


@torch.no_grad()
def deletion_insertion(
    model: nn.Module,
    image: torch.Tensor,
    saliency: torch.Tensor,
    target: Optional[int] = None,
    steps: Optional[int] = None,
    cell: int = 16,
    baseline: str = "mean",
    fill: Optional[torch.Tensor] = None,
    blur_sigma: float = 8.0,
    n_random: int = 3,
    seed: int = 0,
    chunk: int = 50,
) -> dict:
    """Faithfulness of ``saliency`` (H, W) for one ``image`` (C, H, W) given as model input (already normalised).

    ``steps`` defaults to the number of cells (196 for 224 px and 16 px cells). ``fill`` is the dataset mean colour
    in model-input space, shape (C,) or (C, 1, 1); with baseline "mean" and no ``fill`` the zero tensor is used, which
    is the mean colour of the pretraining statistics. baseline "blur" uses the Gaussian-blurred image for deletion too;
    "zero" uses zeros for deletion. Insertion always starts from the blurred image.
    """
    if image.ndim != 3 or saliency.ndim != 2:
        raise ValueError("image must be (C, H, W) and saliency (H, W)")
    was_training = model.training
    model.eval()
    c, h, w = image.shape
    if h % cell or w % cell:
        raise ValueError("image size must be divisible by cell")
    x = image[None]
    blurred = gaussian_blur(x, blur_sigma)
    if baseline == "mean":
        base_del = (fill.view(1, -1, 1, 1).to(x) if fill is not None else torch.zeros_like(x)).expand_as(x)
    elif baseline == "blur":
        base_del = blurred
    elif baseline == "zero":
        base_del = torch.zeros_like(x)
    else:
        raise ValueError(f"unknown baseline: {baseline}")
    if target is None:
        target = int(model(x).argmax(1))
    n_cells = (h // cell) * (w // cell)
    steps = steps or n_cells
    order = F.avg_pool2d(saliency[None, None].float(), cell).reshape(-1).argsort(descending=True)
    fractions, d, i = _curves(model, x, base_del, blurred, order, cell, n_cells, steps, target, chunk)
    rd, ri = [], []
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_random):
        ro = torch.randperm(n_cells, generator=g).to(x.device)
        _, d_r, i_r = _curves(model, x, base_del, blurred, ro, cell, n_cells, steps, target, chunk)
        rd.append(_auc(d_r, fractions)); ri.append(_auc(i_r, fractions))
    model.train(was_training)
    d_auc, i_auc = _auc(d, fractions), _auc(i, fractions)
    rand_d = sum(rd) / len(rd) if rd else float("nan")
    rand_i = sum(ri) / len(ri) if ri else float("nan")
    return {
        "deletion_auc": d_auc, "insertion_auc": i_auc,
        "random_deletion_auc": rand_d, "random_insertion_auc": rand_i,
        "deletion_minus_random": d_auc - rand_d, "insertion_minus_random": i_auc - rand_i,
        "deletion_curve": d.cpu().tolist(), "insertion_curve": i.cpu().tolist(),
        "fractions": fractions.cpu().tolist(), "target": target,
    }
