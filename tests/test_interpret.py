"""Smoke tests for the interpretability modules on tiny models and synthetic inputs."""
import numpy as np
import pytest
import torch
from torch import nn

from src.interpret import AttentionRollout, GradCAM, deletion_insertion, find_last_conv, unwrap
from src.interpret.concepts import cluster_label_table, cluster_patches, exemplar_crops, patch_features
from src.interpret.rollout import rollout_from_attentions


class TinyCNN(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(8, k)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Wrapper(nn.Module):  # mimics a registry model that holds the network as .backbone
    def __init__(self, inner):
        super().__init__()
        self.backbone = inner

    def forward(self, x):
        return self.backbone(x)


def tiny_vit(img=32, patch=8, k=3):
    timm = pytest.importorskip("timm")
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=img, patch_size=patch, depth=2,
                             embed_dim=32, num_heads=2, num_classes=k).eval()


def test_gradcam_on_tiny_cnn():
    torch.manual_seed(0)
    net = TinyCNN().eval()
    x = torch.randn(2, 3, 16, 16)
    with GradCAM(net) as cam:
        m = cam(x)
        m_true = cam(x, target=torch.tensor([0, 1]))
    assert m.shape == (2, 16, 16) and m_true.shape == (2, 16, 16)
    assert m.min() >= 0 and m.max() <= 1 + 1e-6 and m.max() > 0
    assert find_last_conv(net) is net.features[2]


def test_gradcam_matches_manual_computation():
    torch.manual_seed(1)
    net = TinyCNN().eval()
    x = torch.randn(1, 3, 8, 8)
    pre = net.features[:3](x).detach().requires_grad_(True)  # output of the last conv, before its ReLU
    act = pre
    logit = net.head(torch.relu(pre).mean((2, 3)))[0, 2]
    logit.backward()
    expected = torch.relu((act.grad.mean((2, 3), keepdim=True) * act).sum(1)).detach()
    got = GradCAM(net)(x, target=2)
    exp = (expected - expected.min()) / (expected.max() - expected.min() + 1e-8)
    assert torch.allclose(got, exp, atol=1e-5)  # feature map is already 8x8, so no resampling


def test_gradcam_with_frozen_weights_and_wrapper():
    net = Wrapper(TinyCNN().eval())
    for p in net.parameters():
        p.requires_grad_(False)
    assert unwrap(net) is net.backbone
    assert GradCAM(net)(torch.randn(1, 3, 16, 16)).shape == (1, 16, 16)


def test_rollout_on_tiny_vit():
    vit = tiny_vit()
    x = torch.randn(2, 3, 32, 32)
    before = [m.fused_attn for m in AttentionRollout(vit).attn_modules]
    r = AttentionRollout(vit)(x)
    assert r.shape == (2, 32, 32) and r.min() >= 0 and r.max() <= 1 + 1e-6
    assert [m.fused_attn for m in AttentionRollout(vit).attn_modules] == before  # flag restored


def test_rollout_algebra_identity_attention_and_uniform():
    n = 5
    ident = torch.eye(n).expand(1, 2, n, n)
    rel = rollout_from_attentions([ident, ident], num_prefix=1)
    assert torch.allclose(rel, torch.zeros(1, n - 1), atol=1e-6)  # cls attends only to itself
    uni = torch.full((1, 2, n, n), 1 / n)
    rel = rollout_from_attentions([uni], num_prefix=1)
    assert torch.allclose(rel, rel[:, :1].expand_as(rel))  # symmetric input gives equal patch relevance


class BrightSquareNet(nn.Module):
    """Class-1 logit is the mean of the top-left 8x8 block, so that block is the evidence."""

    def forward(self, x):
        s = x[:, 0, :8, :8].mean((1, 2))
        return torch.stack([torch.zeros_like(s), s * 10], 1)


def _synthetic():
    img = torch.zeros(3, 16, 16)
    img[0, :8, :8] = 1.0
    good = torch.zeros(16, 16)
    good[:8, :8] = 1.0
    return img, good, 1 - good


def test_faithfulness_good_vs_bad_saliency():
    net = BrightSquareNet()
    img, good, bad = _synthetic()
    g = deletion_insertion(net, img, good, target=1, steps=4, cell=4, baseline="zero")
    b = deletion_insertion(net, img, bad, target=1, steps=4, cell=4, baseline="zero")
    assert g["deletion_auc"] < b["deletion_auc"]
    assert g["insertion_auc"] > b["insertion_auc"]
    assert len(g["fractions"]) == 5 and g["deletion_curve"][0] == pytest.approx(g["insertion_curve"][-1])
    assert 0 <= g["deletion_auc"] <= 1 and 0 <= g["insertion_auc"] <= 1


def test_faithfulness_blur_baseline_and_default_target():
    img, good, _ = _synthetic()
    out = deletion_insertion(BrightSquareNet(), img, good, steps=4, cell=4, baseline="blur")
    assert out["target"] == 1 and np.isfinite(out["deletion_auc"])
    with pytest.raises(ValueError):
        deletion_insertion(BrightSquareNet(), img, good, cell=5)


def test_concepts_on_tiny_vit():
    vit = tiny_vit()
    x = torch.randn(6, 3, 32, 32)
    feats, grid = patch_features(vit, x)
    assert feats.shape == (6, 16, 32) and grid == (4, 4)
    res = cluster_patches(feats.numpy(), grid, k=3, n_exemplars=2)
    assert res.assignments.shape == (6, 16) and all(len(v) <= 2 for v in res.exemplars.values())
    crops = exemplar_crops(x, res, 0)
    assert crops and crops[0].shape[0] == 3 and crops[0].shape[1:] == (8, 8)
    table = cluster_label_table(res, np.array([0, 1, 2, 0, 1, 2]), 3)
    assert table.shape == (3, 3) and np.allclose(table.sum(1), 1)
