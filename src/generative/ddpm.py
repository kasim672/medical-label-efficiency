"""Class-conditional DDPM with classifier-free guidance, EMA, and samplers.

Images are float tensors in [-1, 1], shape (B, 3, H, W). The network predicts
the noise eps. Labels are dropped to the null class with probability
``p_uncond`` during training so one network gives conditional and
unconditional predictions.
"""
from __future__ import annotations

import copy
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .schedule import DiffusionConstants, cosine_betas, extract, make_constants


class GaussianDiffusion(nn.Module):
    def __init__(self, model: nn.Module, timesteps: int = 1000, p_uncond: float = 0.1) -> None:
        super().__init__()
        if not 0.0 <= p_uncond < 1.0:
            raise ValueError("p_uncond must be in [0, 1)")
        self.model = model
        self.num_classes = int(model.num_classes)
        self.p_uncond = p_uncond
        self.c: DiffusionConstants = make_constants(cosine_betas(timesteps))

    @property
    def timesteps(self) -> int:
        return self.c.timesteps

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return extract(self.c.sqrt_alpha_bar, t) * x0 + extract(self.c.sqrt_one_minus_alpha_bar, t) * noise

    def loss(self, x0: torch.Tensor, y: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Mean-squared eps-prediction loss with label dropout."""
        b = x0.shape[0]
        dev = x0.device
        t = torch.randint(0, self.timesteps, (b,), device=dev, generator=generator)
        noise = torch.randn(x0.shape, device=dev, generator=generator)
        drop = torch.rand(b, device=dev, generator=generator) < self.p_uncond
        y_in = torch.where(drop, torch.full_like(y, self.num_classes), y)
        pred = self.model(self.q_sample(x0, t, noise), t, y_in)
        return F.mse_loss(pred, noise)

    def _eps(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance: float) -> torch.Tensor:
        """Guided noise estimate: eps_u + w * (eps_c - eps_u). w=1 is plain conditional."""
        if guidance == 1.0:
            return self.model(x, t, y)
        null = torch.full_like(y, self.num_classes)
        both = self.model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        eps_c, eps_u = both.chunk(2)
        return eps_u + guidance * (eps_c - eps_u)

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        image_size: int = 64,
        guidance: float = 2.0,
        steps: Optional[int] = None,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw samples in [-1, 1].

        The sampler is DDIM (Song et al., 2021) on a strided timestep sequence.
        ``eta=0`` is deterministic given the initial noise. ``eta=1`` with
        ``steps == timesteps`` has the variance of ancestral DDPM sampling.
        The predicted x0 is clipped to [-1, 1] at every step.
        """
        was_training = self.model.training
        self.model.eval()
        dev = labels.device
        b = labels.shape[0]
        T = self.timesteps
        steps = steps or T
        if not 1 <= steps <= T:
            raise ValueError("steps must be in [1, timesteps]")
        seq = torch.linspace(T - 1, 0, steps, device=dev).round().long().unique(sorted=True).flip(0)
        x = torch.randn((b, 3, image_size, image_size), device=dev, generator=generator)
        ab = self.c.alpha_bar.to(dev)
        for i, ti in enumerate(seq):
            t = torch.full((b,), int(ti), device=dev, dtype=torch.long)
            eps = self._eps(x, t, labels, guidance)
            a_t = ab[ti]
            a_prev = ab[seq[i + 1]] if i + 1 < len(seq) else torch.ones((), device=dev)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()  # re-derive eps after clipping x0
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=0).sqrt()
            dir_xt = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
            noise = torch.randn(x.shape, device=dev, generator=generator) if i + 1 < len(seq) else torch.zeros_like(x)
            x = a_prev.sqrt() * x0 + dir_xt + sigma * noise
        self.model.train(was_training)
        return x.clamp(-1, 1)


class EMA:
    """Exponential moving average of model weights (kept as a separate copy)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


def to_unit(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1]."""
    return (x.clamp(-1, 1) + 1) / 2


def to_signed(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] -> [-1, 1]."""
    return x * 2 - 1
