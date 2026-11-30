"""Attention rollout (Abnar and Zuidema, 2020) for timm Vision Transformers.

timm blocks may use fused scaled-dot-product attention, which never builds the
attention matrix. ``AttentionRollout`` switches ``fused_attn`` off on every
attention module for the duration of the call and records the softmax output
through a forward hook on ``attn_drop``.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .common import normalise_map, unwrap, upsample_map


def rollout_from_attentions(attns: list[torch.Tensor], num_prefix: int = 1, discard_ratio: float = 0.0) -> torch.Tensor:
    """Combine per-layer attention (B, heads, N, N) into patch relevance (B, N - num_prefix).

    A_hat_l = 0.5 * mean_heads(A_l) + 0.5 * I, rows renormalised; rollout = A_hat_L ... A_hat_1.
    With a class token, relevance is the class-token row. Without prefix tokens, the mean over rows.
    """
    if not attns:
        raise ValueError("no attention matrices recorded")
    b, _, n, _ = attns[0].shape
    eye = torch.eye(n, device=attns[0].device)
    roll = eye.expand(b, n, n).clone()
    for a in attns:
        a = a.mean(1)
        if discard_ratio > 0:
            flat = a.flatten(1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                thr = flat.kthvalue(k, dim=1).values[:, None, None]
                a = torch.where(a <= thr, torch.zeros_like(a), a)
        a = 0.5 * a + 0.5 * eye
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    rel = roll[:, 0, num_prefix:] if num_prefix > 0 else roll.mean(1)
    return rel


class AttentionRollout:
    def __init__(self, model: nn.Module, discard_ratio: float = 0.0) -> None:
        self.model = model
        self.vit = unwrap(model)
        self.discard_ratio = discard_ratio
        self.attn_modules = [m for m in self.vit.modules() if hasattr(m, "attn_drop") and hasattr(m, "qkv")]
        if not self.attn_modules:
            raise ValueError("no timm-style attention modules (with qkv and attn_drop) found")

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, H, W) relevance maps in [0, 1] over the input image."""
        was_training = self.model.training
        self.model.eval()
        recorded: list[torch.Tensor] = []
        saved = [getattr(m, "fused_attn", None) for m in self.attn_modules]
        hooks = []
        for m in self.attn_modules:
            if hasattr(m, "fused_attn"):
                m.fused_attn = False
            hooks.append(m.attn_drop.register_forward_hook(lambda _m, inp, _out: recorded.append(inp[0].detach())))
        try:
            self.model(x)
        finally:
            for h in hooks:
                h.remove()
            for m, s in zip(self.attn_modules, saved):
                if s is not None:
                    m.fused_attn = s
            self.model.train(was_training)
        num_prefix = int(getattr(self.vit, "num_prefix_tokens", 1))
        rel = rollout_from_attentions(recorded, num_prefix, self.discard_ratio)
        grid = getattr(getattr(self.vit, "patch_embed", None), "grid_size", None)
        if grid is None:
            side = int(round(rel.shape[1] ** 0.5))
            grid = (side, side)
        if grid[0] * grid[1] != rel.shape[1]:
            raise ValueError(f"patch grid {grid} does not match {rel.shape[1]} patch tokens")
        rel = rel.reshape(-1, *grid)
        return normalise_map(upsample_map(rel, tuple(x.shape[-2:])))
