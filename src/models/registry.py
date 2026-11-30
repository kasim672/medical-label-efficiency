"""Backbone registry: frozen feature extractors and fine-tunable encoders with exact preprocessing.

Every backbone is wrapped in ``FeatureBackbone`` whose forward pass returns a (B, feat_dim) tensor.
``build_backbone(name)`` returns the module and the matching PIL-to-tensor transform.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import yaml
from torchvision import transforms
from torchvision.transforms import InterpolationMode

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "backbones.yaml"
_INTERP = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR}


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    source: str
    model_id: str
    hf_repo: str
    family: str
    feat_dim: int
    input_size: int
    mean: tuple
    std: tuple
    interpolation: str
    licence: str
    ft_batch_size: int
    ft_grad_checkpointing: bool = False
    weights_required: bool = False


def load_specs(path: str | Path = CONFIG_PATH) -> dict[str, BackboneSpec]:
    raw = yaml.safe_load(Path(path).read_text())["backbones"]
    return {k: BackboneSpec(name=k, **{**v, "mean": tuple(v["mean"]), "std": tuple(v["std"])})
            for k, v in raw.items()}


def make_transform(spec: BackboneSpec) -> transforms.Compose:
    """Resize (only if needed) then ToTensor and Normalize. No crop, no augmentation."""
    return transforms.Compose([
        transforms.Resize((spec.input_size, spec.input_size), interpolation=_INTERP[spec.interpolation]),
        transforms.ToTensor(),
        transforms.Normalize(spec.mean, spec.std),
    ])


class FeatureBackbone(nn.Module):
    """Encoder returning pooled features of shape (B, feat_dim)."""

    def __init__(self, encoder: nn.Module, spec: BackboneSpec, pool: str = "default"):
        super().__init__()
        self.encoder = encoder
        self.spec = spec
        self.feat_dim = spec.feat_dim
        self.pool = pool  # kept for provenance; RETFound pooling is done by timm (fc_norm, avg over patch tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(enable)


@dataclass
class LoadReport:
    missing_keys: list = field(default_factory=list)
    unexpected_keys: list = field(default_factory=list)
    note: str = ""


def _build_timm(spec: BackboneSpec, pretrained: bool) -> tuple[nn.Module, LoadReport]:
    import timm
    kwargs: dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
    if spec.family == "vit":
        kwargs["img_size"] = spec.input_size
    enc = timm.create_model(spec.model_id, **kwargs)
    # timm drops the classifier (num_classes=0) when loading, so the report is empty by construction.
    return enc, LoadReport(note="timm create_model(pretrained, num_classes=0); classifier dropped on load")


def _build_open_clip(spec: BackboneSpec, pretrained: bool) -> tuple[nn.Module, LoadReport]:
    import open_clip
    if not pretrained:
        raise ValueError("open_clip backbones are only built with pretrained weights")
    model, _ = open_clip.create_model_from_pretrained(spec.model_id)
    trunk = model.visual.trunk
    trunk.global_pool = "token"           # class token, no projection
    trunk.reset_classifier(0)
    trunk.head = nn.Identity()
    return trunk, LoadReport(note="open_clip.create_model_from_pretrained; vision tower trunk only")


def _build_retfound(spec: BackboneSpec, pretrained: bool, weights: Optional[str]) -> tuple[nn.Module, LoadReport]:
    import timm
    enc = timm.create_model(spec.model_id, pretrained=False, num_classes=0, global_pool="avg",
                            img_size=spec.input_size, fc_norm=True, class_token=True)
    report = LoadReport(note="architecture only (random init)")
    if pretrained:
        if not weights:
            raise FileNotFoundError(
                "RETFound weights are gated and not bundled. Pass weights=<path to RETFound_mae_natureCFP.pth>.")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        state = {k: v for k, v in state.items() if not k.startswith(("decoder", "mask_token", "head."))}
        res = enc.load_state_dict(state, strict=False)
        report = LoadReport(list(res.missing_keys), list(res.unexpected_keys), "loaded from local checkpoint")
    return enc, report


def missing_weights_reason(name: str, weights: Optional[str], specs: Optional[dict[str, BackboneSpec]] = None) -> Optional[str]:
    """Return a reason string when ``name`` needs local weights that are absent, else None.

    Backbones with ``weights_required`` (RETFound) are skipped by the run drivers instead of failing.
    """
    specs = specs or load_specs()
    if name not in specs:
        raise KeyError(f"unknown backbone {name!r}; choose from {sorted(specs)}")
    if not specs[name].weights_required:
        return None
    if not weights:
        return f"{name}: gated weights not provided (--weights); not run"
    if not Path(weights).is_file():
        return f"{name}: weights file {weights!r} not found; not run"
    return None


def build_backbone(name: str, pretrained: bool = True, weights: Optional[str] = None,
                   specs: Optional[dict[str, BackboneSpec]] = None):
    """Return (FeatureBackbone, transform, LoadReport) for a registered backbone name."""
    specs = specs or load_specs()
    if name not in specs:
        raise KeyError(f"unknown backbone {name!r}; choose from {sorted(specs)}")
    spec = specs[name]
    if spec.source == "timm":
        enc, rep = _build_timm(spec, pretrained)
        pool = "default"
    elif spec.source == "open_clip":
        enc, rep = _build_open_clip(spec, pretrained)
        pool = "default"
    elif spec.source == "retfound":
        enc, rep = _build_retfound(spec, pretrained, weights)
        pool = "avg_patch_fc_norm"
    else:
        raise ValueError(f"unknown source {spec.source!r}")
    return FeatureBackbone(enc, spec, pool), make_transform(spec), rep


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Classifier(nn.Module):
    """Backbone plus a linear head, used for fine-tuning."""

    def __init__(self, backbone: FeatureBackbone, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.feat_dim, n_classes)
        nn.init.zeros_(self.head.bias)
        nn.init.trunc_normal_(self.head.weight, std=2e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
