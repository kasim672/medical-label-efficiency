"""Protocol configuration, augmentation, validation subsets and data wiring."""
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data.medmnist_data import make_label_subsets, raw_path
from src.train.augment import build_train_transform
from src.train.data import protocol, val_subset_indices

P = protocol("configs/protocol.yaml")


def test_protocol_values_match_protocol_document():
    ft, lp = P["finetune"], P["linear_probe"]
    assert P["test"]["bootstrap_resamples"] == 2000 and P["validation"]["policy"] == "same_fraction"
    assert ft["effective_batch"] == 32 and ft["layer_decay"] == 0.75 and ft["weight_decay"] == 0.05
    assert (ft["steps_min"], ft["steps_max"], ft["warmup_frac"]) == (300, 6000, 0.1)
    assert ft["lr_grid"] == [3e-5, 1e-4, 3e-4] and ft["focal_gamma"] == 2.0 and ft["cb_beta"] == 0.999
    assert lp["C"] == 1.0 and lp["max_iter"] == 1000 and lp["secondary_C_grid"] == [0.01, 0.1, 1.0, 10.0]
    assert P["datasets"]["dermamnist"]["size"] == 224 and P["label_fractions"] == [0.01, 0.05, 0.10, 1.0]


def test_every_configured_size_is_listed_in_the_data_config():
    D = yaml.safe_load(Path("configs/data.yaml").read_text())
    for name, info in P["datasets"].items():
        assert str(info["size"]) in D["datasets"][name]["files"]
    assert "deferred_files" not in D


def test_flips_per_dataset_and_transform_runs():
    assert P["datasets"]["retinamnist"]["flips"] == {"horizontal": False, "vertical": False}
    names = lambda ds: [type(t).__name__ for t in build_train_transform(
        32, lambda x: x, P["datasets"][ds]["flips"]).transforms]
    assert "RandomHorizontalFlip" not in names("retinamnist") and "RandomVerticalFlip" not in names("retinamnist")
    assert "RandomHorizontalFlip" in names("dermamnist") and "RandomResizedCrop" in names("dermamnist")
    out = build_train_transform(32, lambda x: x, P["datasets"]["dermamnist"]["flips"])(Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)))
    assert out.size == (32, 32)


def test_validation_subset_is_stratified_deterministic_and_full_at_one():
    y = np.repeat(np.arange(5), [50, 20, 30, 15, 10])
    a = val_subset_indices(y, 0.01, 1, "same_fraction")
    b = val_subset_indices(y, 0.01, 1, "same_fraction")
    assert (a == b).all() and set(y[a]) == set(range(5)) and len(a) < len(y)
    assert len(val_subset_indices(y, 1.0, 1, "same_fraction")) == len(y)
    big = val_subset_indices(y, 0.1, 0, "same_fraction")
    assert set(a.tolist()) <= set(val_subset_indices(y, 0.05, 1, "same_fraction").tolist())
    assert len(big) >= len(a)


def test_subset_rule_is_nested_and_covers_every_class():
    y = np.repeat(np.arange(7), [3, 5, 9, 2, 9, 60, 2])
    s = make_label_subsets(y)["seed_0"]
    assert set(s["0.01"]) <= set(s["0.05"]) <= set(s["0.1"]) <= set(s["1"])
    assert set(y[s["0.01"]]) == set(range(7))


@pytest.mark.data
def test_committed_splits_match_official_class_counts():
    import json
    for name, n_train in (("retinamnist", 1080), ("dermamnist", 7007)):
        path = Path(f"data/splits/{name}_train_label_subsets.json")
        d = json.loads(path.read_text())
        assert d["n_train"] == n_train and len(d["subsets"]["seed_0"]["1"]) == n_train


@pytest.mark.data
@pytest.mark.integration
def test_registry_on_real_retinamnist_images_offline():
    if not raw_path("retinamnist", 224).exists():
        pytest.skip("retinamnist_224.npz not downloaded")
    import torch
    from src.data.medmnist_data import get_dataset
    from src.models.registry import build_backbone
    bb, tf, _ = build_backbone("dinov2_vits14", pretrained=False)
    ds = get_dataset("retinamnist", "test", size=224, transform=tf)
    x = torch.stack([ds[i][0] for i in range(2)])
    assert bb.eval()(x).shape == (2, 384)
