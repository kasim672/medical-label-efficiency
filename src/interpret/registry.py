"""Connection between the interpretability tools and the backbone registry (``src.models.registry``)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from src.models.registry import Classifier, build_backbone

from .common import unwrap
from .gradcam import GradCAM, token_reshape
from .rollout import AttentionRollout


def build_explainable(name: str, n_classes: int, weights: Optional[str] = None, pretrained: bool = True,
                      head_state: Optional[dict] = None):
    """Registry backbone plus a linear head, and its input transform.

    ``head_state`` is an optional ``state_dict`` of a fine-tuned ``Classifier``. Without it the head is the
    untrained initialisation, so the maps describe the pretrained encoder and carry no task training.
    """
    backbone, tf, _ = build_backbone(name, pretrained=pretrained, weights=weights if name == "retfound_vitl16" else None)
    model = Classifier(backbone, n_classes)
    if head_state is not None:
        model.load_state_dict(head_state)
    return model.eval(), tf


def uses_attention(model: nn.Module) -> bool:
    """True when the innermost network has timm-style attention modules, so ``AttentionRollout`` applies."""
    return any(hasattr(m, "attn_drop") and hasattr(m, "qkv") for m in unwrap(model).modules())


def make_gradcam(model: nn.Module) -> GradCAM:
    """Grad-CAM on the last convolutional stage (``layer4``) of a CNN, or on the patch tokens entering the attention
    of the last transformer block (``blocks[-1].norm1``) of a ViT, folded to the patch grid.

    The output of the last block is not used: the class token alone feeds the head, so the gradient on the patch
    tokens at that point is exactly zero and the map would be empty.
    """
    net = unwrap(model)
    if uses_attention(model):
        grid = tuple(net.patch_embed.grid_size)
        return GradCAM(model, net.blocks[-1].norm1, reshape=token_reshape(grid, int(getattr(net, "num_prefix_tokens", 1))))
    if hasattr(net, "layer4"):
        return GradCAM(model, net.layer4)
    return GradCAM(model)


def explain(model: nn.Module, x: torch.Tensor, method: str, target=None) -> torch.Tensor:
    """(B, H, W) maps in [0, 1]. method: 'gradcam' or 'rollout' (rollout needs a ViT)."""
    if method == "rollout":
        return AttentionRollout(model)(x)
    if method == "gradcam":
        with make_gradcam(model) as cam:
            return cam(x, target)
    raise ValueError(f"unknown method {method!r}")


def available_methods(model: nn.Module) -> list[str]:
    return ["gradcam", "rollout"] if uses_attention(model) else ["gradcam"]
