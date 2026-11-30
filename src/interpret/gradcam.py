"""Grad-CAM (Selvaraju et al., 2017) for convolutional networks."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .common import normalise_map, unwrap, upsample_map


def token_reshape(grid: tuple, num_prefix: int = 1):
    """Reshape function for ViT block outputs: drop prefix tokens, fold patch tokens to (B, D, h, w)."""
    def fn(t: torch.Tensor) -> torch.Tensor:
        t = t[:, num_prefix:, :]
        return t.reshape(t.shape[0], grid[0], grid[1], t.shape[-1]).permute(0, 3, 1, 2)
    return fn


def find_last_conv(model: nn.Module) -> nn.Module:
    """Last ``nn.Conv2d`` in module registration order. Raises if there is none."""
    last = None
    for m in unwrap(model).modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("no Conv2d found; pass target_layer explicitly")
    return last


class GradCAM:
    """Grad-CAM for a model returning logits (B, K).

    cam = ReLU(sum_k alpha_k A_k), alpha_k = spatial mean of d score / d A_k.
    ``target_layer`` should output a (B, C, h, w) feature map. The default is
    the last convolution. For ResNet-style networks pass the last residual
    stage (for example ``model.layer4``) when the last Conv2d is a shortcut
    projection that is not on the main path.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None, reshape=None) -> None:
        """``reshape`` maps a recorded (B, N, D) token tensor, or its gradient, to (B, D, h, w) (see ``token_reshape``)."""
        self.model = model
        self.reshape = reshape
        self.layer = target_layer if target_layer is not None else find_last_conv(model)
        self._act: Optional[torch.Tensor] = None
        self._grad: Optional[torch.Tensor] = None
        self._h = self.layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _m, _inp, out: torch.Tensor) -> None:
        if not out.requires_grad:
            return
        self._act = out
        out.register_hook(lambda g: setattr(self, "_grad", g))

    def close(self) -> None:
        self._h.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __call__(self, x: torch.Tensor, target: Optional[torch.Tensor | int] = None) -> torch.Tensor:
        """Return maps (B, H, W) in [0, 1], upsampled to the input size.

        ``target`` is a class index, a (B,) tensor of indices, or None for the predicted class.
        """
        was_training = self.model.training
        self.model.eval()
        self._act = self._grad = None
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)  # ensures the graph exists even if all weights are frozen
            logits = self.model(x)
            if logits.ndim != 2:
                raise ValueError(f"expected logits of shape (B, K), got {tuple(logits.shape)}")
            if target is None:
                idx = logits.argmax(1)
            elif isinstance(target, int):
                idx = torch.full((x.shape[0],), target, device=x.device, dtype=torch.long)
            else:
                idx = target.to(x.device).long()
            score = logits.gather(1, idx[:, None]).sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()
        if self._act is None or self._grad is None:
            raise RuntimeError("target layer produced no activation; check that it is on the forward path")
        act, grad = self._act, self._grad
        if self.reshape is not None:
            act, grad = self.reshape(act), self.reshape(grad)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(1)).detach()
        self.model.train(was_training)
        return normalise_map(upsample_map(cam, tuple(x.shape[-2:])))
