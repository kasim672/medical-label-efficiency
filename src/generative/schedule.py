"""Noise schedules and the derived diffusion constants."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def cosine_betas(timesteps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """Cosine schedule of Nichol and Dhariwal (2021). Returns betas of shape (T,)."""
    if timesteps < 2:
        raise ValueError("timesteps must be at least 2")
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
    return betas.clamp(max=max_beta).float()


def linear_betas(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64).float()


@dataclass(frozen=True)
class DiffusionConstants:
    """Precomputed 1-D tensors of length T (float32)."""

    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bar: torch.Tensor
    alpha_bar_prev: torch.Tensor
    sqrt_alpha_bar: torch.Tensor
    sqrt_one_minus_alpha_bar: torch.Tensor
    sqrt_recip_alpha_bar: torch.Tensor
    sqrt_recipm1_alpha_bar: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_coef1: torch.Tensor
    posterior_coef2: torch.Tensor

    @property
    def timesteps(self) -> int:
        return int(self.betas.shape[0])


def make_constants(betas: torch.Tensor) -> DiffusionConstants:
    b = betas.double()
    alphas = 1.0 - b
    ab = torch.cumprod(alphas, dim=0)
    ab_prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
    post_var = b * (1.0 - ab_prev) / (1.0 - ab)
    f = lambda t: t.float()  # noqa: E731
    return DiffusionConstants(
        betas=f(b),
        alphas=f(alphas),
        alpha_bar=f(ab),
        alpha_bar_prev=f(ab_prev),
        sqrt_alpha_bar=f(ab.sqrt()),
        sqrt_one_minus_alpha_bar=f((1 - ab).sqrt()),
        sqrt_recip_alpha_bar=f((1.0 / ab).sqrt()),
        sqrt_recipm1_alpha_bar=f((1.0 / ab - 1).sqrt()),
        posterior_variance=f(post_var),
        posterior_coef1=f(b * ab_prev.sqrt() / (1 - ab)),
        posterior_coef2=f((1 - ab_prev) * alphas.sqrt() / (1 - ab)),
    )


def extract(values: torch.Tensor, t: torch.Tensor, ndim: int = 4) -> torch.Tensor:
    """Gather values[t] and reshape to (B, 1, ..., 1) for broadcasting."""
    out = values.to(t.device)[t]
    return out.reshape(t.shape[0], *([1] * (ndim - 1)))
