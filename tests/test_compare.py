"""Paired comparison from saved test probabilities (synthetic data)."""
import numpy as np
import pytest

from src.eval.compare import load_runs, paired_comparison


def _probs(y, acc, k, rng):
    p = rng.dirichlet(np.ones(k), size=len(y)) * 0.2
    right = rng.random(len(y)) < acc
    pred = np.where(right, y, (y + 1) % k)
    p[np.arange(len(y)), pred] += 0.8
    return p / p.sum(1, keepdims=True)


def test_clear_difference_is_supported_and_reversed_is_not():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 100)
    a = [_probs(y, 0.9, 3, rng) for _ in range(3)]
    b = [_probs(y, 0.6, 3, rng) for _ in range(3)]
    r = paired_comparison(y, a, b, n_boot=200)
    assert r["d"] > 0.2 and r["ci95"][0] > 0 and r["supported"]
    assert not paired_comparison(y, b, a, n_boot=200)["supported"]


def test_identical_models_give_zero_difference():
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(3), 50)
    a = [_probs(y, 0.7, 3, rng) for _ in range(2)]
    r = paired_comparison(y, a, a, n_boot=100)
    assert r["d"] == 0 and not r["supported"]


def test_load_runs(tmp_path):
    y = np.array([0, 1, 0, 1])
    for s in range(2):
        np.savez(tmp_path / f"s{s}.npz", probs=np.full((4, 2), 0.5), y=y)
    yy, ps = load_runs(str(tmp_path / "s*.npz"))
    assert len(ps) == 2 and np.array_equal(yy, y)
    with pytest.raises(FileNotFoundError):
        load_runs(str(tmp_path / "none*.npz"))


def test_macro_f1_metric_for_h4():
    rng = np.random.default_rng(2)
    y = np.repeat(np.arange(3), 100)
    a = [_probs(y, 0.9, 3, rng) for _ in range(3)]
    b = [_probs(y, 0.6, 3, rng) for _ in range(3)]
    r = paired_comparison(y, a, b, min_diff=0.02, n_boot=200, metric="macro_f1")
    assert r["metric"] == "macro_f1" and r["d"] > 0.2 and r["supported"]
    assert paired_comparison(y, a, b, n_boot=200)["metric"] == "balanced_accuracy"
