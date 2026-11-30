"""Arms 1 to 4 of the augmentation experiment: construction, leakage guards, dry run and 2-step smoke runs.

Synthetic data and tiny models only, CPU. No real data, no weights and no training of a real model.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torchvision import transforms

from src.data.medmnist_data import MedMNISTDataset, make_label_subsets
from src.generative.augment import SyntheticBank
from src.generative.train import build_model
from src.train import run_augmentation as ra
from src.train.arms import (LeakageError, build_arm_train_set, check_bank_clean, class_balanced_weights,
                            expected_provenance, indices_sha256, plan_arm)

NAME, K, FRACTION = "retinamnist", 5, 0.1
TRAIN_COUNTS, N_VAL, N_TEST = [200, 60, 100, 90, 50], 40, 60


def _images(n, seed):
    return np.random.default_rng(seed).integers(0, 255, (n, 64, 64, 3), dtype=np.uint8)


@pytest.fixture()
def data_root(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    y_train = np.repeat(np.arange(K), TRAIN_COUNTS)
    sets = {"train": (_images(len(y_train), 0), y_train),
            "val": (_images(N_VAL, 1), np.arange(N_VAL) % K),
            "test": (_images(N_TEST, 2), np.arange(N_TEST) % K)}
    for split, (x, y) in sets.items():
        np.save(cache / f"{NAME}_64_{split}_images.npy", x)
        np.save(cache / f"{NAME}_64_{split}_labels.npy", y)
    make_label_subsets(y_train, fractions=(0.1,), seeds=(0, 1), save_path=tmp_path / "splits" / f"{NAME}_train_label_subsets.json")
    return tmp_path


def _split(root, split, tf=None):
    x = np.load(root / "cache" / f"{NAME}_64_{split}_images.npy")
    y = np.load(root / "cache" / f"{NAME}_64_{split}_labels.npy")
    return MedMNISTDataset(x, y, NAME, split, 64, tf)


def _subset(root, seed=0):
    from src.train.data import train_subset_indices
    return train_subset_indices(NAME, FRACTION, seed, str(root))


def _bank(plan, expected, seed=7):
    labs = np.concatenate([np.full(n, c) for c, n in plan.synthetic_per_class.items()]).astype(np.int64)
    return SyntheticBank(_images(len(labs), seed), labs, {**expected, "split": "train"})


# ---------------------------------------------------------------- arm construction

def test_plan_arms_follow_protocol(data_root):
    idx = _subset(data_root)
    labels = _split(data_root, "train").labels[idx]
    counts = np.bincount(labels, minlength=K)
    assert counts.tolist() == [20, 6, 10, 9, 5]
    plans = {a: plan_arm(a, labels, K) for a in (1, 2, 3, 4)}
    assert all(p.n_real == 50 for p in plans.values())
    assert [p.n_synthetic for p in plans.values()] == [0, 0, 0, 29]
    assert plans[4].minority == (1, 4) and plans[4].synthetic_per_class == {1: 14, 4: 15}   # to the largest class (20)
    assert [p.sampler for p in plans.values()] == ["uniform", "class_balanced", "uniform", "uniform"]
    assert [p.classical_augmentation for p in plans.values()] == [False, False, True, False]
    assert [p.needs_bank for p in plans.values()] == [False, False, False, True]
    with pytest.raises(ValueError):
        plan_arm(5, labels, K)


def test_synthetic_count_is_capped_at_five_times_the_real_count():
    labels = np.repeat(np.arange(3), [100, 40, 2])
    plan = plan_arm(4, labels, 3)
    assert plan.synthetic_per_class == {2: 10}


def test_class_balanced_weights_give_equal_class_mass():
    y = np.repeat(np.arange(3), [8, 4, 1])
    w = class_balanced_weights(y, 3)
    assert np.allclose([w[y == c].sum() for c in range(3)], 1.0)


def _arm_sets(root, seed=0):
    idx = _subset(root, seed)
    base = _split(root, "train")
    labels = base.labels[idx]
    plain = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])
    aug = transforms.Compose([transforms.RandomResizedCrop(64, scale=(0.7, 1.0)), plain])
    out = {}
    for arm in (1, 2, 3, 4):
        plan = plan_arm(arm, labels, K)
        exp = expected_provenance(NAME, FRACTION, seed, idx)
        bank = _bank(plan, exp) if arm == 4 else None
        out[arm] = (plan, *build_arm_train_set(plan, base, idx, base.labels, K, plain, aug, bank, exp), base, aug)
    return out


def test_arm_training_sets_contents(data_root):
    arms = _arm_sets(data_root)
    for arm in (1, 2, 3):
        plan, ds, labels, w, base, _ = arms[arm]
        assert len(ds) == 50 and len(labels) == 50
        assert (w is not None) == (arm == 2)
    plan, ds, labels, w, base, aug = arms[4]
    assert len(ds) == 79 and np.bincount(labels, minlength=K).tolist() == [20, 20, 10, 9, 20] and w is None
    x, y, meta = ds[60]                                  # a synthetic item
    assert meta["is_synthetic"] and y in (1, 4) and x.shape == (3, 16, 16)
    assert not ds[0][2].get("is_synthetic")              # a real item
    assert base.transform is None                        # the caller's dataset is not changed
    assert "RandomResizedCrop" in [type(t).__name__ for t in arms[3][1].dataset.transform.transforms]
    assert "RandomResizedCrop" not in [type(t).__name__ for t in arms[1][1].dataset.transform.transforms]


def test_real_indices_stay_in_the_labelled_subset(data_root):
    plan, ds, *_ = _arm_sets(data_root, 1)[4]
    assert set(ds.indices.tolist()) == set(_subset(data_root, 1).tolist())


# ---------------------------------------------------------------- leakage

@pytest.mark.parametrize("split", ["val", "test"])
def test_bank_with_a_validation_or_test_image_is_refused(data_root, split):
    idx = _subset(data_root)
    base = _split(data_root, "train")
    plan = plan_arm(4, base.labels[idx], K)
    exp = expected_provenance(NAME, FRACTION, 0, idx)
    bank = _bank(plan, exp)
    bank.images[3] = _split(data_root, split).images[5]
    forbidden = {s: _split(data_root, s).images for s in ("val", "test")}
    with pytest.raises(LeakageError, match=split):
        build_arm_train_set(plan, base, idx, base.labels, K, lambda x: x, lambda x: x, bank, exp, forbidden)


@pytest.mark.parametrize("key,value", [("split", "val"), ("source_split", "test")])
def test_bank_declaring_a_non_train_origin_is_refused(key, value):
    bank = SyntheticBank(_images(2, 0), np.array([1, 1]), {key: value})
    with pytest.raises(LeakageError):
        check_bank_clean(bank, {})


def test_clean_bank_passes_and_empty_bank_is_allowed(data_root):
    forbidden = {s: _split(data_root, s).images for s in ("val", "test")}
    check_bank_clean(SyntheticBank(_images(4, 9), np.zeros(4, np.int64), {"split": "train"}), forbidden)
    check_bank_clean(SyntheticBank(np.zeros((0, 64, 64, 3), np.uint8), np.zeros(0, np.int64), {}), forbidden)


def test_validation_split_cannot_be_the_base_of_an_arm(data_root):
    val = _split(data_root, "val")
    plan = plan_arm(1, val.labels[:10], K)
    with pytest.raises(ValueError, match="train split"):
        build_arm_train_set(plan, val, np.arange(10), val.labels, K, lambda x: x, lambda x: x)


def test_bank_of_another_seed_or_subset_is_refused(data_root):
    idx = _subset(data_root, 0)
    base = _split(data_root, "train")
    plan = plan_arm(4, base.labels[idx], K)
    wrong = _bank(plan, expected_provenance(NAME, FRACTION, 1, _subset(data_root, 1)))
    with pytest.raises(ValueError, match="provenance"):
        build_arm_train_set(plan, base, idx, base.labels, K, lambda x: x, lambda x: x, wrong,
                            expected_provenance(NAME, FRACTION, 0, idx))


def test_bank_with_a_majority_class_or_too_many_images_is_refused(data_root):
    idx = _subset(data_root)
    base = _split(data_root, "train")
    plan = plan_arm(4, base.labels[idx], K)
    exp = expected_provenance(NAME, FRACTION, 0, idx)
    bad = SyntheticBank(_images(3, 4), np.array([0, 1, 1]), exp)           # class 0 is the largest class
    with pytest.raises(ValueError, match="minority"):
        build_arm_train_set(plan, base, idx, base.labels, K, lambda x: x, lambda x: x, bad, exp)
    many = SyntheticBank(_images(20, 4), np.full(20, 1), exp)             # allowed: 14
    with pytest.raises(ValueError, match="at most"):
        build_arm_train_set(plan, base, idx, base.labels, K, lambda x: x, lambda x: x, many, exp)


def test_arm4_without_a_bank_fails(data_root):
    idx = _subset(data_root)
    base = _split(data_root, "train")
    with pytest.raises(ValueError, match="bank"):
        build_arm_train_set(plan_arm(4, base.labels[idx], K), base, idx, base.labels, K, lambda x: x, lambda x: x)


# ---------------------------------------------------------------- generator checkpoint

GEN_CFG = {"model": {"base_channels": 8, "channel_mults": [1, 2], "num_res_blocks": 1, "attn_resolutions": [],
                     "image_size": 64, "dropout": 0.0},
           "diffusion": {"timesteps": 10, "p_uncond": 0.1}, "sampling": {"guidance": 2.0, "steps": 2}}


def _write_generator(root, data_root, seed=0, subset_seed=None, with_run=True):
    gdir = ra.generator_dir(root, NAME, FRACTION, seed)
    gdir.mkdir(parents=True)
    model = build_model(GEN_CFG, K)
    torch.save({"model": model.state_dict(), "ema": model.state_dict(), "step": 12, "num_classes": K}, gdir / "ddpm.pt")
    if with_run:
        idx = _subset(data_root, seed if subset_seed is None else subset_seed)
        (gdir / "run.json").write_text(json.dumps({"args": {"dataset": NAME, "fraction": FRACTION, "seed": seed},
                                                   "subset_indices": idx.tolist()}))
    return gdir


def test_generator_absent_returns_none(tmp_path, data_root):
    assert ra.load_generator(tmp_path / "nothing", GEN_CFG, NAME, FRACTION, 0, _subset(data_root), "cpu") is None


def test_generator_trained_on_another_subset_is_refused(tmp_path, data_root):
    gdir = _write_generator(tmp_path / "gen", data_root, seed=0, subset_seed=1)
    with pytest.raises(ValueError, match="different labelled subset"):
        ra.load_generator(gdir, GEN_CFG, NAME, FRACTION, 0, _subset(data_root, 0), "cpu")


def test_generator_without_run_json_is_refused(tmp_path, data_root):
    gdir = _write_generator(tmp_path / "gen", data_root, with_run=False)
    with pytest.raises(ValueError, match="run.json"):
        ra.load_generator(gdir, GEN_CFG, NAME, FRACTION, 0, _subset(data_root), "cpu")


# ---------------------------------------------------------------- driver

class TinyBackbone(nn.Module):
    feat_dim = 8

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.spec = SimpleNamespace(family="cnn", ft_grad_checkpointing=False, input_size=16, ft_batch_size=8)

    def forward(self, x):
        return self.conv(x).mean((2, 3))


def _tiny_build(name, weights=None, **_):
    tf = transforms.Compose([transforms.Resize((16, 16)), transforms.ToTensor()])
    return TinyBackbone(), tf, None


def _args(data_root, tmp_path, *extra):
    return ["--backbones", "tiny", "--datasets", NAME, "--fraction", "0.1", "--seeds", "0", "--lr", "tiny=1e-3",
            "--data-root", str(data_root), "--checkpoint-dir", str(tmp_path / "ck"),
            "--output-dir", str(tmp_path / "out"), "--device", "cpu", *extra]


@pytest.fixture()
def tiny_models(monkeypatch, tmp_path):
    import src.models.registry as reg
    monkeypatch.setattr(reg, "build_backbone", _tiny_build)
    cfg_path = tmp_path / "gen.yaml"
    cfg_path.write_text(yaml.safe_dump(GEN_CFG))
    return ["--generative-config", str(cfg_path)]


def test_dry_run_prints_the_plan_and_runs_nothing(data_root, tmp_path, capsys, monkeypatch):
    import src.models.registry as reg
    monkeypatch.setattr(reg, "build_backbone", lambda *a, **k: pytest.fail("a model was built in a dry run"))
    ra.main(_args(data_root, tmp_path, "--dry-run"))
    out = capsys.readouterr().out
    assert "planned runs: 4" in out
    for name in ("arm1_real_only", "arm2_class_balanced_sampler", "arm3_classical_augmentation", "arm4_synthetic_g1"):
        assert name in out
    assert "n_synthetic=29" in out and "synthetic={1: 14, 4: 15}" in out and "no --generator-dir" in out
    assert not (tmp_path / "out").exists() and not (tmp_path / "ck").exists()


def test_dry_run_reports_generator_status(data_root, tmp_path, capsys):
    ra.main(_args(data_root, tmp_path, "--dry-run", "--generator-dir", str(tmp_path / "gen")))
    assert "MISSING" in capsys.readouterr().out
    _write_generator(tmp_path / "gen", data_root)
    ra.main(_args(data_root, tmp_path, "--dry-run", "--generator-dir", str(tmp_path / "gen")))
    assert "generator=found" in capsys.readouterr().out


def test_fraction_one_is_rejected(data_root, tmp_path):
    with pytest.raises(SystemExit):
        ra.main(_args(data_root, tmp_path, "--dry-run")[:4] + ["--fraction", "1.0"] + _args(data_root, tmp_path)[6:])


def test_missing_generator_skips_arm4_cleanly(data_root, tmp_path, tiny_models, capsys):
    ra.main(_args(data_root, tmp_path, "--arms", "4", "--generator-dir", str(tmp_path / "none"), *tiny_models))
    assert "SKIP arm 4" in capsys.readouterr().out
    assert not list((tmp_path / "out").glob("*/test_metrics.json"))


def test_two_step_smoke_run_of_every_arm(data_root, tmp_path, tiny_models, capsys):
    _write_generator(tmp_path / "gen", data_root)
    ra.main(_args(data_root, tmp_path, "--steps", "2", "--no-checkpoint", "--generator-dir", str(tmp_path / "gen"),
                  *tiny_models))
    runs = sorted((tmp_path / "out").glob("*__arm*"))
    assert [r.name.split("__")[4] for r in runs] == ["arm1_real_only", "arm2_class_balanced_sampler",
                                                     "arm3_classical_augmentation", "arm4_synthetic_g1"]
    for r in runs:
        res = json.loads((r / "test_metrics.json").read_text())
        assert res["steps"] == 2 and res["val_full"]["metrics"] and (r / "test_probs.npz").exists()
        for key in ("balanced_accuracy", "macro_f1", "macro_auroc_ovr", "ece", "qwk"):
            assert np.isfinite(res["test"]["metrics"][key])
        assert len(res["test"]["per_class_recall"]) == K and "test_ci" in res
        info = json.loads((r / "arm_info.json").read_text())
        assert info["n_train_total"] == (79 if "arm4" in r.name else 50)
        with np.load(r / "test_probs.npz") as z:
            assert z["probs"].shape == (N_TEST, K)                   # evaluated on the real test split only
    assert json.loads((runs[1] / "test_metrics.json").read_text())["sampler"] == "class_balanced_with_replacement"
    info4 = json.loads((runs[3] / "arm_info.json").read_text())
    assert info4["bank_source"]["generator_steps"] == 12 and info4["bank_source"]["split"] == "train"
    assert info4["bank_source"]["subset_sha256"] == indices_sha256(_subset(data_root))
    bank = SyntheticBank.load(tmp_path / "out" / "banks" / f"bank_{NAME}_f0.1_s0.npz")
    assert bank.images.shape == (29, 64, 64, 3) and set(bank.labels.tolist()) == {1, 4}
    capsys.readouterr()
    ra.main(_args(data_root, tmp_path, "--steps", "2", "--generator-dir", str(tmp_path / "gen"), *tiny_models))
    assert capsys.readouterr().out.count("DONE") == 4              # a finished run is not repeated
