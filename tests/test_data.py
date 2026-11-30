"""Tests for src.data.medmnist_data. Synthetic tests always run; real-data tests skip when files are absent."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow plain `pytest` without a pythonpath setting
    sys.path.insert(0, str(REPO_ROOT))

from src.data import medmnist_data as md  # noqa: E402

REAL_ROOT = REPO_ROOT / "data"


def _synthetic_root(tmp_path, name="retinamnist", size=64, counts=None, n_classes=5, seed=0):
    rng = np.random.default_rng(seed)
    counts = counts or {"train": 60, "val": 10, "test": 20}
    arrays = {}
    for split, n in counts.items():
        labels = np.arange(n) % n_classes
        rng.shuffle(labels)
        arrays[f"{split}_images"] = rng.integers(0, 256, size=(n, size, size, 3), dtype=np.uint8)
        arrays[f"{split}_labels"] = labels.reshape(-1, 1).astype(np.uint8)
    raw = tmp_path / "raw"
    raw.mkdir()
    np.savez(raw / f"{name}_{size}.npz", **arrays)
    return tmp_path, arrays


# ---------------------------------------------------------------- class names and validation

def test_class_names_lengths():
    assert len(md.class_names("retinamnist")) == 5
    assert len(md.class_names("dermamnist")) == 7
    assert "melanoma" in md.class_names("dermamnist")


def test_class_names_returns_copy():
    names = md.class_names("dermamnist")
    names.append("x")
    assert len(md.class_names("dermamnist")) == 7


@pytest.mark.parametrize("args", [("bogus", "train", 64), ("retinamnist", "dev", 64), ("retinamnist", "train", 99)])
def test_invalid_arguments_raise(args, tmp_path):
    with pytest.raises(ValueError):
        md.get_dataset(args[0], args[1], size=args[2], root=tmp_path)


def test_missing_file_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        md.get_dataset("retinamnist", "train", size=64, root=tmp_path)


# ---------------------------------------------------------------- dataset access (synthetic)

def test_get_dataset_item_contract(tmp_path):
    root, arrays = _synthetic_root(tmp_path)
    ds = md.get_dataset("retinamnist", "train", size=64, root=root)
    assert len(ds) == 60
    img, label, meta = ds[3]
    assert isinstance(img, Image.Image) and img.size == (64, 64) and img.mode == "RGB"
    assert isinstance(label, int) and label == int(arrays["train_labels"][3, 0])
    assert meta["image_id"] == "retinamnist_train_00003"
    assert meta["split"] == "train" and meta["size"] == 64 and meta["source"] == "DeepDRiD"
    assert meta["class_name"] == md.class_names("retinamnist")[label]
    assert np.array_equal(np.asarray(img), arrays["train_images"][3])


def test_transform_is_applied(tmp_path):
    root, _ = _synthetic_root(tmp_path)
    ds = md.get_dataset("retinamnist", "val", size=64, root=root, transform=lambda im: np.asarray(im).shape)
    img, _, _ = ds[0]
    assert img == (64, 64, 3)


def test_splits_have_expected_lengths(tmp_path):
    root, _ = _synthetic_root(tmp_path)
    assert [len(md.get_dataset("retinamnist", s, 64, root)) for s in md.SPLITS] == [60, 10, 20]


def test_load_labels_flat_int64(tmp_path):
    root, arrays = _synthetic_root(tmp_path)
    labels = md.load_labels("retinamnist", "test", 64, root)
    assert labels.shape == (20,) and labels.dtype == np.int64
    assert np.array_equal(labels, arrays["test_labels"].reshape(-1))


def test_cache_roundtrip_uses_memmap(tmp_path):
    root, arrays = _synthetic_root(tmp_path)
    written = md.prepare_cache("retinamnist", 64, root)
    assert len(written) == 6 and all(p.exists() for p in written)
    ds = md.get_dataset("retinamnist", "train", 64, root)
    assert isinstance(ds.images, np.memmap)
    assert np.array_equal(np.asarray(ds[5][0]), arrays["train_images"][5])


def test_dataset_rejects_length_mismatch():
    with pytest.raises(ValueError):
        md.MedMNISTDataset(np.zeros((3, 4, 4, 3), np.uint8), np.zeros(2), "retinamnist", "train", 64)


def test_dataset_works_with_dataloader(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader
    import torchvision.transforms as T

    root, _ = _synthetic_root(tmp_path)
    ds = md.get_dataset("retinamnist", "train", 64, root, transform=T.ToTensor())
    xb, yb, metab = next(iter(DataLoader(ds, batch_size=8, num_workers=0)))
    assert xb.shape == (8, 3, 64, 64) and yb.shape == (8,)
    assert len(metab["image_id"]) == 8


# ---------------------------------------------------------------- label subsets

def _imbalanced_labels():
    return np.repeat(np.arange(5), [400, 300, 200, 70, 30])


def test_subsets_nested_for_every_seed():
    subs = md.make_label_subsets(_imbalanced_labels())
    for seed, per in subs.items():
        keys = sorted(per, key=float)
        for small, large in zip(keys, keys[1:]):
            assert set(per[small]) <= set(per[large]), (seed, small, large)


def test_subsets_stratified_with_minimum_one_per_class():
    labels = _imbalanced_labels()
    subs = md.make_label_subsets(labels, fractions=(0.01, 0.05, 0.1, 1.0))
    for per in subs.values():
        counts = md.subset_class_counts(labels, per["0.01"], 5)
        assert min(counts) >= 1
        assert counts == [4, 3, 2, 1, 1]  # round(0.01 * n), at least 1
    assert subs["seed_0"]["0.1"] and len(subs["seed_0"]["0.1"]) == 40 + 30 + 20 + 7 + 3


def test_full_fraction_returns_everything():
    labels = _imbalanced_labels()
    subs = md.make_label_subsets(labels)
    for per in subs.values():
        assert per["1"] == list(range(len(labels)))


def test_subsets_are_deterministic_and_seed_dependent():
    labels = _imbalanced_labels()
    a = md.make_label_subsets(labels)
    b = md.make_label_subsets(labels)
    assert a == b
    assert a["seed_0"]["0.1"] != a["seed_1"]["0.1"]


def test_subsets_indices_valid_sorted_unique():
    labels = _imbalanced_labels()
    for per in md.make_label_subsets(labels).values():
        for idx in per.values():
            assert idx == sorted(set(idx))
            assert 0 <= idx[0] and idx[-1] < len(labels)


def test_subset_independent_of_input_order_of_fractions():
    labels = _imbalanced_labels()
    a = md.make_label_subsets(labels, fractions=(0.01, 0.1))
    b = md.make_label_subsets(labels, fractions=(0.1, 0.01))
    assert a == b


def test_tiny_class_keeps_its_single_image():
    labels = np.array([0] * 50 + [1])
    subs = md.make_label_subsets(labels, fractions=(0.01,), seeds=(0,))
    assert md.subset_class_counts(labels, subs["seed_0"]["0.01"], 2) == [1, 1]


@pytest.mark.parametrize("bad", [(0.0,), (1.5,), (-0.1,)])
def test_invalid_fractions_raise(bad):
    with pytest.raises(ValueError):
        md.make_label_subsets(_imbalanced_labels(), fractions=bad)


def test_empty_labels_raise():
    with pytest.raises(ValueError):
        md.make_label_subsets(np.array([], dtype=int))


def test_labels_with_trailing_axis_accepted():
    labels = _imbalanced_labels().reshape(-1, 1)
    assert md.make_label_subsets(labels, seeds=(0,))["seed_0"]["1"] == list(range(len(labels)))


def test_save_and_load_roundtrip(tmp_path):
    labels = _imbalanced_labels()
    path = tmp_path / "splits" / "x.json"
    subs = md.make_label_subsets(labels, save_path=path)
    payload = json.loads(path.read_text())
    assert payload["n_train"] == len(labels)
    assert payload["class_counts"] == {"0": 400, "1": 300, "2": 200, "3": 70, "4": 30}
    assert md.load_label_subsets(path) == subs


# ---------------------------------------------------------------- real data (skipped when absent)

def _have(name, size):
    return md.raw_path(name, size, REAL_ROOT).exists()


@pytest.mark.parametrize("name", ["retinamnist", "dermamnist"])
def test_real_64_counts_match_official(name):
    if not _have(name, 64):
        pytest.skip(f"{name}_64.npz not downloaded")
    for split, n in md.EXPECTED_COUNTS[name].items():
        labels = md.load_labels(name, split, 64, REAL_ROOT)
        assert len(labels) == n
        assert labels.min() >= 0 and labels.max() < len(md.class_names(name))


def test_real_retinamnist_item_contract():
    if not _have("retinamnist", 64):
        pytest.skip("retinamnist_64.npz not downloaded")
    ds = md.get_dataset("retinamnist", "test", size=64, root=REAL_ROOT)
    img, label, meta = ds[0]
    assert img.size == (64, 64) and 0 <= label < 5 and meta["split"] == "test"


@pytest.mark.parametrize("name", ["retinamnist", "dermamnist"])
def test_real_committed_splits_match_labels(name):
    path = md.splits_path(name, REAL_ROOT)
    if not path.exists() or not _have(name, 64):
        pytest.skip("splits or data not present")
    labels = md.load_labels(name, "train", 64, REAL_ROOT)
    subs = md.load_label_subsets(path)
    assert subs == md.make_label_subsets(labels)


@pytest.mark.parametrize("name", ["retinamnist", "dermamnist"])
def test_real_labels_identical_across_sizes(name):
    if not (_have(name, 64) and _have(name, 224)):
        pytest.skip("both sizes not downloaded")
    for split in md.SPLITS:
        assert np.array_equal(md.load_labels(name, split, 64, REAL_ROOT),
                              md.load_labels(name, split, 224, REAL_ROOT))


# ---------------------------------------------------------------- leakage module and config consistency

def test_lesion_statistics_on_synthetic_table():
    import pandas as pd
    from src.data.leakage import lesion_statistics

    meta = pd.DataFrame({
        "lesion_id": ["a", "a", "b", "c", "c", "c"],
        "dx": ["nv", "nv", "mel", "bkl", "bkl", "bkl"],
    })
    stats = lesion_statistics(meta)
    assert stats["n_unique_lesions"] == 3
    assert stats["n_lesions_with_multiple_images"] == 2
    assert stats["n_images_in_multi_image_lesions"] == 5
    assert stats["max_images_per_lesion"] == 3
    assert stats["lesions_with_conflicting_dx"] == 0
    assert stats["images_per_class"]["nv"] == 2


def test_simulated_overlap_is_zero_without_repeated_lesions_and_high_with_them():
    import pandas as pd
    from src.data.leakage import simulate_image_level_split

    unique = pd.DataFrame({"lesion_id": [f"l{i}" for i in range(2000)], "dx": "nv"})
    assert simulate_image_level_split(unique, n_draws=5)["share_of_test_images_with_lesion_in_train_mean"] == 0.0
    repeated = pd.DataFrame({"lesion_id": [f"l{i // 20}" for i in range(2000)], "dx": "nv"})
    assert simulate_image_level_split(repeated, n_draws=5)["share_of_test_images_with_lesion_in_train_mean"] > 0.9


def test_config_matches_code_constants():
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text())
    for name, spec in cfg["datasets"].items():
        assert spec["n_samples"] == md.EXPECTED_COUNTS[name]
        assert spec["licence"] == md.LICENCE[name]
        assert spec["source"] == md.SOURCE[name]
        for size, f in spec["files"].items():
            assert f["name"] == f"{name}_{size}.npz" and len(f["md5"]) == 32 and f["bytes"] > 0
    assert cfg["download_budget_bytes"] == 1_500_000_000


def test_real_dermamnist_128_item_contract():
    if not _have("dermamnist", 128):
        pytest.skip("dermamnist_128.npz not downloaded")
    ds = md.get_dataset("dermamnist", "val", size=128, root=REAL_ROOT)
    img, label, meta = ds[0]
    assert img.size == (128, 128) and 0 <= label < 7 and meta["source"] == "HAM10000"


# ---------------------------------------------------------------- command-line modules on synthetic data

def _synthetic_cfg(root, name="retinamnist", size=64):
    from src.data.verify import md5_of

    path = md.raw_path(name, size, root)
    return {"datasets": {name: {"files": {str(size): {"name": path.name, "bytes": path.stat().st_size,
                                                       "md5": md5_of(path)}}}}}


def test_verify_reports_counts_and_md5(tmp_path, monkeypatch):
    from src.data import verify as vf

    root, arrays = _synthetic_root(tmp_path, counts={"train": 1080, "val": 120, "test": 400})
    rep = vf.verify("retinamnist", 64, root, _synthetic_cfg(root), with_duplicates=True)
    assert rep["md5_ok"] and rep["counts_match_official"]
    assert rep["splits"]["train"]["class_counts"] == [216] * 5
    assert rep["exact_duplicates"]["groups_spanning_splits"] == 0


def test_verify_detects_exact_duplicates_across_splits(tmp_path):
    from src.data import verify as vf

    root, arrays = _synthetic_root(tmp_path)
    arrays["test_images"][0] = arrays["train_images"][0]
    np.savez(md.raw_path("retinamnist", 64, root), **arrays)
    md.prepare_cache("retinamnist", 64, root)
    assert vf.exact_duplicates("retinamnist", 64, root)["groups_spanning_splits"] == 1


def test_verify_flags_wrong_counts(tmp_path):
    from src.data import verify as vf

    root, _ = _synthetic_root(tmp_path)  # 60/10/20 instead of 1080/120/400
    rep = vf.verify("retinamnist", 64, root, _synthetic_cfg(root), with_duplicates=False)
    assert rep["counts_match_official"] is False


def test_make_splits_cli_writes_files(tmp_path, monkeypatch):
    from src.data import make_splits

    root, arrays = _synthetic_root(tmp_path, counts={"train": 200, "val": 20, "test": 40})
    monkeypatch.setattr("sys.argv", ["make_splits", "--root", str(root), "--datasets", "retinamnist"])
    make_splits.main()
    subs = md.load_label_subsets(md.splits_path("retinamnist", root))
    assert set(subs) == {"seed_0", "seed_1", "seed_2"}
    counts = json.loads((root / "splits" / "retinamnist_subset_class_counts.json").read_text())
    assert min(counts["seed_0"]["0.01"]) >= 1


def test_leakage_cli_writes_json(tmp_path, monkeypatch):
    import pandas as pd
    from src.data import leakage

    table = pd.DataFrame({"lesion_id": [f"l{i // 2}" for i in range(400)], "dx": ["nv"] * 400})
    meta_path, out = tmp_path / "meta.tab", tmp_path / "out.json"
    table.to_csv(meta_path, sep="\t", index=False)
    monkeypatch.setattr("sys.argv", ["leakage", "--metadata", str(meta_path), "--out", str(out)])
    leakage.main()
    assert json.loads(out.read_text())["lesion_statistics"]["n_unique_lesions"] == 200


def test_prepare_cache_missing_raw_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        md.prepare_cache("retinamnist", 64, tmp_path)
