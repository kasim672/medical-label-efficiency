"""Interpretability driver on tiny random models (CPU)."""
import dataclasses

import numpy as np
import timm
import torch

from src.interpret.run_interpret import analyse_images
from src.models.registry import Classifier, FeatureBackbone, load_specs


def _spec(feat, size):
    return dataclasses.replace(next(iter(load_specs().values())), feat_dim=feat, input_size=size)


def vit_classifier(k=3, size=32):
    enc = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=size, patch_size=8,
                            embed_dim=32, depth=3, num_heads=2)
    return Classifier(FeatureBackbone(enc, _spec(32, size)), k).eval()


def cnn_classifier(k=3, size=32):
    enc = timm.create_model("resnet18", pretrained=False, num_classes=0)
    return Classifier(FeatureBackbone(enc, _spec(512, size)), k).eval()


def test_vit_driver_returns_both_methods_and_sanity():
    torch.manual_seed(0)
    imgs = torch.randn(3, 3, 32, 32)
    out = analyse_images(vit_classifier(), imgs, n_random=1, n_sanity=2, cell=8)
    assert set(out["summary"]) == {"gradcam", "rollout"}
    assert len(out["rows"]) == 6
    for s in out["summary"].values():
        assert s["n_images"] == 3 and np.isfinite(s["deletion_minus_random_mean"])
    assert sum("sanity_spearman" in r for r in out["rows"]) == 4


def test_cnn_driver_uses_gradcam_only():
    imgs = torch.randn(2, 3, 32, 32)
    out = analyse_images(cnn_classifier(), imgs, n_random=1, n_sanity=1, cell=8)
    assert set(out["summary"]) == {"gradcam"}
