"""Shared helpers."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def unwrap(model: nn.Module) -> nn.Module:
    """Return the innermost network of nested wrappers exposing ``.backbone``, ``.model`` or ``.encoder``.

    A registry ``Classifier`` unwraps to its ``FeatureBackbone`` and then to the timm network (``.encoder``).
    """
    for _ in range(8):
        for attr in ("backbone", "model", "encoder"):
            inner = getattr(model, attr, None)
            if isinstance(inner, nn.Module):
                model = inner
                break
        else:
            return model
    return model


def normalise_map(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalise each map in a (B, H, W) tensor to [0, 1]. Constant maps become zeros."""
    flat = cam.flatten(1)
    lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    span = hi - lo
    out = (flat - lo) / torch.where(span > 0, span, torch.ones_like(span))  # exact zero span: map becomes zeros
    return out.reshape(cam.shape)


def upsample_map(cam: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """(B, h, w) -> (B, H, W) bilinear."""
    return F.interpolate(cam[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
