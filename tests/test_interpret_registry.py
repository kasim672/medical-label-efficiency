"""Interpretability tools on registry-style models (Classifier around FeatureBackbone), random weights, CPU."""
import dataclasses

import numpy as np
import pytest
import timm
import torch
from torch import nn

from src.interpret import (AttentionRollout, GradCAM, available_methods, deletion_insertion, explain, make_gradcam,
                           stratified_sample, unwrap)
from src.interpret.faithfulness import gaussian_blur
from src.interpret.registry import build_explainable
from src.interpret.sanity import (fails_sanity_check, randomise_all, randomise_top_down, rank_correlation)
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


def test_unwrap_reaches_timm_network():
    assert unwrap(vit_classifier()).__class__.__name__ == "VisionTransformer"
    assert unwrap(cnn_classifier()).__class__.__name__ == "ResNet"


def test_rollout_and_vit_gradcam_on_registry_classifier():
    m, x = vit_classifier(), torch.randn(2, 3, 32, 32)
    assert available_methods(m) == ["gradcam", "rollout"]
    r = AttentionRollout(m)(x)
    g = explain(m, x, "gradcam")
    for out in (r, g):
        assert out.shape == (2, 32, 32) and float(out.min()) >= 0 and float(out.max()) <= 1 + 1e-6


def test_cnn_gradcam_uses_layer4_and_has_no_rollout():
    m, x = cnn_classifier(), torch.randn(2, 3, 32, 32)
    assert available_methods(m) == ["gradcam"]
    cam = make_gradcam(m)
    assert cam.layer is unwrap(m).layer4
    cam.close()
    assert explain(m, x, "gradcam", target=1).shape == (2, 32, 32)
    with pytest.raises(ValueError):
        explain(m, x, "rollout")


def test_vit_gradcam_token_reshape_matches_manual():
    m, x = vit_classifier(), torch.randn(1, 3, 32, 32)
    with make_gradcam(m) as cam:
        got = cam(x, 0)
    net = unwrap(m)
    store = {}
    def grab(_m, _i, o):
        o.retain_grad()
        store["o"] = o
    h = net.blocks[-1].norm1.register_forward_hook(grab)
    xx = x.clone().requires_grad_(True)
    m(xx)[0, 0].backward()
    h.remove()
    o = store["o"]
    a = o[:, 1:].reshape(1, 4, 4, -1).permute(0, 3, 1, 2)
    gr = o.grad[:, 1:].reshape(1, 4, 4, -1).permute(0, 3, 1, 2)
    cam_ref = torch.relu((gr.mean((2, 3), keepdim=True) * a).sum(1))[None]
    ref = torch.nn.functional.interpolate(cam_ref, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
    lo, hi = ref.min(), ref.max()
    ref = (ref - lo) / (hi - lo).clamp(min=1e-8)
    assert torch.allclose(got, ref, atol=1e-5)


def test_build_explainable_offline_random_weights():
    m, tf = build_explainable("resnet50_in1k", 5, pretrained=False)
    assert isinstance(m, Classifier) and m.head.out_features == 5 and not m.training


class _Probe(nn.Module):
    """Class 1 probability rises with the brightness of the top-left quadrant."""
    def forward(self, x):
        s = x[:, :, :8, :8].mean((1, 2, 3))
        return torch.stack([-s, s], 1)


def _img():
    img = torch.zeros(3, 16, 16); img[:, :8, :8] = 1.0
    good = torch.zeros(16, 16); good[:8, :8] = 1.0
    return img, good


def test_faithfulness_defaults_random_baseline_and_step_count():
    img, good = _img()
    out = deletion_insertion(_Probe(), img, good, target=1, cell=4, n_random=3)
    assert len(out["fractions"]) == 17          # one step per cell: 4 x 4 cells
    assert out["deletion_minus_random"] < 0 < out["insertion_minus_random"]
    bad = deletion_insertion(_Probe(), img, 1 - good, target=1, cell=4, n_random=3)
    assert bad["deletion_minus_random"] > 0 > bad["insertion_minus_random"] - 1e-9 or bad["insertion_auc"] < out["insertion_auc"]


def test_faithfulness_protocol_settings_on_224_input():
    net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
    out = deletion_insertion(net, torch.randn(3, 224, 224), torch.rand(224, 224), cell=16, n_random=1, chunk=100)
    assert len(out["fractions"]) == 197 and out["random_deletion_auc"] == out["random_deletion_auc"]


def test_mean_colour_fill_is_used_for_deletion():
    img, good = _img()
    fill = torch.full((3,), 0.5)
    a = deletion_insertion(_Probe(), img, good, target=1, cell=4, n_random=0, fill=fill)
    b = deletion_insertion(_Probe(), img, good, target=1, cell=4, n_random=0)
    assert a["deletion_curve"][-1] != b["deletion_curve"][-1]


def test_gaussian_blur_preserves_mean_and_size():
    x = torch.rand(1, 3, 64, 64)
    y = gaussian_blur(x, 2.0)
    assert y.shape == x.shape and abs(float(y.mean() - x.mean())) < 0.02 and float(y.std()) < float(x.std())
    assert gaussian_blur(torch.rand(1, 3, 16, 16), 8.0).shape == (1, 3, 16, 16)


def test_stratified_sample_rules():
    y = np.repeat([0, 1, 2, 3, 4], [174, 46, 92, 68, 20])
    s = stratified_sample(y, 100, 10, seed=0)
    assert len(s) == 100 and len(set(s)) == 100
    assert (np.bincount(y[s], minlength=5) >= 10).all()
    assert (stratified_sample(y, 100, 10, seed=0) == s).all() and (stratified_sample(y, 100, 10, seed=1) != s).any()


def test_randomisation_changes_weights_and_lowers_correlation():
    m = vit_classifier()
    r = randomise_all(m, seed=0)
    assert not torch.equal(unwrap(m).blocks[0].attn.qkv.weight, unwrap(r).blocks[0].attn.qkv.weight)
    assert torch.equal(unwrap(m).blocks[0].attn.qkv.weight, unwrap(vit_classifier_copy(m)).blocks[0].attn.qkv.weight)
    blocks = list(unwrap(m).blocks)
    c = randomise_top_down(m, blocks, 1, seed=0)
    assert torch.equal(unwrap(m).blocks[0].attn.qkv.weight, unwrap(c).blocks[0].attn.qkv.weight)
    assert not torch.equal(unwrap(m).blocks[-1].attn.qkv.weight, unwrap(c).blocks[-1].attn.qkv.weight)
    assert not torch.equal(m.head.weight, c.head.weight)


def vit_classifier_copy(m):
    import copy
    return copy.deepcopy(m)


def test_rank_correlation_and_sanity_rule():
    a = torch.arange(16.0).reshape(4, 4)
    assert rank_correlation(a, a) == pytest.approx(1.0) and rank_correlation(a, -a) == pytest.approx(-1.0)
    assert np.isnan(rank_correlation(a, torch.ones(4, 4)))
    assert fails_sanity_check([0.9, 0.8, 0.7]) and not fails_sanity_check([0.1, 0.2, -0.3])


def test_normalise_map_keeps_tiny_but_nonzero_ranges():
    from src.interpret.common import normalise_map
    out = normalise_map(torch.tensor([[[0.0, 1e-9], [2e-9, 3e-9]]]))
    assert float(out.max()) == 1.0 and float(out.min()) == 0.0
    assert float(normalise_map(torch.ones(1, 2, 2)).max()) == 0.0


def test_vit_gradcam_is_not_empty_for_cls_pooled_model():
    torch.manual_seed(0)
    m = vit_classifier()
    nn.init.normal_(m.head.weight, std=1.0)
    out = explain(m, torch.randn(2, 3, 32, 32), "gradcam")
    assert float(out.max()) == 1.0
