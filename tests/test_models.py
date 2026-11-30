"""Registry, probe and fine-tuning tests on tiny random models and synthetic tensors (CPU only)."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.models.registry import (Classifier, FeatureBackbone, _build_retfound, build_backbone, count_parameters,
                                 load_specs, make_transform)
from src.train.finetune import (build_optimiser, class_weights, cosine_with_warmup, finetune, make_loss,
                                n_optimisation_steps, predict_probs, train_step)
from src.train.linear_probe import fit_probe


class TinyData(Dataset):
    def __init__(self, n=40, k=3, size=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.y = torch.arange(n) % k
        self.x = torch.randn(n, 3, size, size, generator=g) + self.y.view(-1, 1, 1, 1).float()

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], int(self.y[i]), {"image_id": i}


def tiny_backbone(feat=64):
    enc = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=32, embed_dim=feat,
                            depth=2, num_heads=2)
    spec = dataclasses.replace(next(iter(load_specs().values())), feat_dim=feat, input_size=32)
    return FeatureBackbone(enc, spec)


def test_specs_cover_all_required_backbones():
    specs = load_specs()
    assert set(specs) == {"resnet50_in1k", "vits16_in21k", "dinov2_vits14", "dinov2_vitb14",
                          "biomedclip_vitb16", "retfound_vitl16"}
    assert specs["biomedclip_vitb16"].model_id == "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    assert all(s.input_size == 224 for s in specs.values())


def test_transform_is_exact_normalisation():
    spec = load_specs()["dinov2_vits14"]
    img = Image.new("RGB", (224, 224), (255, 0, 0))
    t = make_transform(spec)(img)
    mean, std = torch.tensor(spec.mean), torch.tensor(spec.std)
    assert t.shape == (3, 224, 224)
    assert torch.allclose(t[:, 0, 0], (torch.tensor([1.0, 0.0, 0.0]) - mean) / std, atol=1e-6)


def test_transform_resizes_other_sizes():
    spec = load_specs()["resnet50_in1k"]
    assert make_transform(spec)(Image.new("RGB", (28, 28))).shape == (3, 224, 224)


def test_unknown_backbone_raises():
    with pytest.raises(KeyError):
        build_backbone("nope")


def test_retfound_requires_weights():
    with pytest.raises(FileNotFoundError):
        build_backbone("retfound_vitl16")


def test_retfound_loader_reports_keys(tmp_path):
    tiny = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, global_pool="avg",
                             fc_norm=True)
    state = dict(tiny.state_dict())
    state["decoder_pred.weight"] = torch.zeros(1)       # MAE-only key must be ignored, not reported
    state.pop("fc_norm.bias")                           # one deliberately missing key
    ck = tmp_path / "fake.pth"
    torch.save({"model": state}, ck)
    spec = dataclasses.replace(load_specs()["retfound_vitl16"], model_id="vit_tiny_patch16_224", feat_dim=192)
    enc, rep = _build_retfound(spec, True, str(ck))
    assert rep.missing_keys == ["fc_norm.bias"] and rep.unexpected_keys == []
    assert enc(torch.randn(1, 3, 224, 224)).shape == (1, 192)


def test_backbone_forward_and_classifier():
    bb = tiny_backbone()
    model = Classifier(bb, 3)
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 3)
    assert count_parameters(model) > count_parameters(bb)


def test_class_weights():
    assert class_weights(np.array([10, 10]), "ce") is None
    w = class_weights(np.array([1000, 10, 1]), "class_balanced")
    assert w[2] > w[1] > w[0] and float(w.sum()) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        class_weights(np.array([1, 2]), "focal")


def test_cosine_schedule_shape():
    vals = [cosine_with_warmup(s, 100, 10) for s in range(100)]
    assert vals[0] < vals[9] <= 1.0 and vals[10] == pytest.approx(1.0)
    assert vals[-1] < 0.01 and all(a >= b for a, b in zip(vals[10:], vals[11:]))


def test_optimiser_groups_no_decay_on_bias():
    model = Classifier(tiny_backbone(), 3)
    opt = build_optimiser(model, 1e-4, 0.05)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.0, 0.05}
    n = sum(len(g["params"]) for g in opt.param_groups)
    assert n == len(list(model.parameters()))


def test_two_step_smoke_changes_weights_and_lowers_nothing_nan():
    torch.manual_seed(0)
    model = Classifier(tiny_backbone(), 3)
    before = model.head.weight.clone()
    opt = build_optimiser(model, 1e-3, 0.05)
    ds = TinyData()
    batch = (ds.x[:8], ds.y[:8])
    losses = [train_step(model, [batch], torch.nn.functional.cross_entropy, opt, None, "cpu", amp="none")
              for _ in range(2)]
    assert all(np.isfinite(losses)) and not torch.equal(before, model.head.weight)


def test_linear_probe_primary_c_fixed_and_missing_class():
    from src.train.linear_probe import PRIMARY_C, select_C
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 30)
    x = rng.normal(size=(90, 8)) + 3 * np.eye(3)[y] @ rng.normal(size=(3, 8))
    xv, yv = x[::3], y[::3]
    res = fit_probe(x, y, 3)
    assert res.C == PRIMARY_C == 1.0 and res.clf.max_iter == 1000
    assert res.predict_proba(x).shape == (90, 3)
    sec = select_C(x, y, xv, yv, 3)
    assert set(sec.grid_val_macro_f1) == {0.01, 0.1, 1.0, 10.0}
    assert sec.C in sec.grid_val_macro_f1
    keep = y < 2   # class 2 absent from the labelled subset: probabilities keep three columns
    p = fit_probe(x[keep], y[keep], 3).predict_proba(xv)
    assert p.shape == (len(xv), 3) and np.allclose(p[:, 2], 0) and np.allclose(p.sum(1), 1)
    bal = fit_probe(x, y, 3, class_weight="balanced")
    assert bal.clf.class_weight == "balanced"


def test_step_rule():
    assert n_optimisation_steps(11) == 300 and n_optimisation_steps(1080) == 1020
    assert n_optimisation_steps(7007) == 6000 and n_optimisation_steps(2000) == 1890


def test_layerwise_decay_orders_learning_rates():
    model = Classifier(tiny_backbone(), 3)
    opt = build_optimiser(model, 1e-3, 0.05, layer_decay=0.75)
    lr = {g["layer_id"]: g["lr"] for g in opt.param_groups}
    assert lr[3] == pytest.approx(1e-3) and lr[2] == pytest.approx(0.75e-3) and lr[0] == pytest.approx(0.75 ** 3 * 1e-3)
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(model.parameters()))


def test_focal_loss_reduces_to_ce_at_gamma_zero_and_downweights_easy():
    logits = torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.2, 0.0]]); y = torch.tensor([0, 1])
    ce = torch.nn.functional.cross_entropy(logits, y)
    assert make_loss("focal_class_balanced", None, gamma=0.0)(logits, y) == pytest.approx(float(ce), rel=1e-5)
    assert make_loss("focal_class_balanced", None, gamma=2.0)(logits, y) < ce


def _cfg(**kw):
    c = {"base_lr": 1e-3, "weight_decay": 0.05, "steps": 4, "warmup_frac": 0.25, "amp": "none", "num_workers": 0,
         "effective_batch": 8, "eval_every": 2, "n_boot": 20, "layer_decay": 0.75, "family": "vit"}
    c.update(kw)
    return c


def test_finetune_last_checkpoint_calibration_and_single_test_evaluation(tmp_path):
    tr, va, te = TinyData(30, seed=1), TinyData(15, seed=2), TinyData(30, seed=3)
    model = Classifier(tiny_backbone(), 3)
    vidx = np.array([0, 1, 2, 3, 4, 5])
    out = finetune(model, tr, va, te, np.asarray(tr.y), 3, False, _cfg(), "cpu", tmp_path / "ck", tmp_path / "out",
                   micro_batch=4, seed=0, loss_kind="class_balanced", val_indices=vidx)
    assert out["steps"] == 4 and out["accumulation"] == 2 and out["n_val_subset"] == 6 and out["n_val_full"] == 15
    assert (tmp_path / "ck" / "last.pt").exists() and not (tmp_path / "ck" / "best.pt").exists()
    assert "secondary_selection" not in out and out["protocol"] == "last checkpoint, no selection"
    saved = json.loads((tmp_path / "out" / "test_metrics.json").read_text())
    assert len(saved["test"]["confusion_matrix"]) == 3 and "temperature" in saved["test_calibrated_same_fraction_val"]
    assert saved["test_ci"]["macro_f1"][1] <= saved["test_ci"]["macro_f1"][2]
    with pytest.raises(RuntimeError, match="evaluated once"):
        finetune(model, tr, va, te, np.asarray(tr.y), 3, False, _cfg(), "cpu", tmp_path / "ck", tmp_path / "out", 4)


def test_finetune_secondary_selection_is_optional_and_labelled(tmp_path):
    tr, va, te = TinyData(30, seed=1), TinyData(15, seed=2), TinyData(30, seed=3)
    out = finetune(Classifier(tiny_backbone(), 3), tr, va, te, np.asarray(tr.y), 3, False,
                   _cfg(secondary_selection=True), "cpu", tmp_path / "c", tmp_path / "o", 4, val_indices=np.arange(6))
    assert out["secondary_selection"]["label_use"] == "more labels than the fraction"
    assert out["secondary_selection"]["selected_step"] in (2, 4)


def test_finetune_handles_train_set_smaller_than_micro_batch(tmp_path):
    tr, va, te = TinyData(5, seed=1), TinyData(9, seed=2), TinyData(9, seed=3)
    out = finetune(Classifier(tiny_backbone(), 3), tr, va, te, np.asarray(tr.y), 3, False, _cfg(effective_batch=4),
                   "cpu", tmp_path / "c", tmp_path / "o", 4, save_checkpoint=False)
    assert out["steps"] == 4 and not (tmp_path / "c").exists()
