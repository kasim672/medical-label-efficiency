"""Paired comparison of two models from saved test probabilities (protocol sections 7 and 10).

Input: for each model, one ``test_probs.npz`` per seed (keys ``probs`` and ``y``, written by ``src.train.finetune``).
Output: seed-mean difference ``d`` in balanced accuracy (first minus second), its 95 % bootstrap interval with one
resample of test images shared by all seeds and models, the larger of the two seed standard deviations (ddof=1),
and whether the support rule of section 10 holds (``d >= min_diff``, interval excludes 0, ``d`` exceeds the
larger standard deviation). No p-value is computed.

Example:
  python -m src.eval.compare --a 'results/ft/dinov2_vits14__retinamnist__f0.1__s*__ce__*/test_probs.npz' \\
      --b 'results/ft/vits16_in21k__retinamnist__f0.1__s*__ce__*/test_probs.npz' --ordinal
"""
from __future__ import annotations

import argparse
import glob
import json
from typing import Sequence

import numpy as np

from src.eval.metrics import BOOTSTRAP_RESAMPLES, bootstrap_seed_mean, compute_metrics

METRIC = "balanced_accuracy"
MIN_DIFF = 0.03


def load_runs(pattern: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Test labels and one probability matrix per file matching ``pattern`` (sorted by path)."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no file matches {pattern!r}")
    y, probs = None, []
    for f in files:
        with np.load(f) as z:
            if y is not None and not np.array_equal(y, z["y"]):
                raise ValueError(f"{f}: test labels differ from the first file")
            y = z["y"].reshape(-1)
            probs.append(z["probs"])
    return y, probs


def seed_std(y: np.ndarray, probs_by_seed: Sequence[np.ndarray], ordinal: bool = False, metric: str = METRIC) -> float:
    """Sample standard deviation (ddof=1) of the metric over seeds; nan with fewer than two seeds."""
    vals = [compute_metrics(y, p, ordinal)[metric] for p in probs_by_seed]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def paired_comparison(y: np.ndarray, probs_a: Sequence[np.ndarray], probs_b: Sequence[np.ndarray],
                      ordinal: bool = False, min_diff: float = MIN_DIFF,
                      n_boot: int = BOOTSTRAP_RESAMPLES, metric: str = METRIC) -> dict:
    ci = bootstrap_seed_mean(y, probs_a, (metric,), ordinal, n_boot, other_probs_by_seed=probs_b)[metric]
    d, lo, hi = ci
    std_a, std_b = seed_std(y, probs_a, ordinal, metric), seed_std(y, probs_b, ordinal, metric)
    larger_std = float(np.nanmax([std_a, std_b])) if not (np.isnan(std_a) and np.isnan(std_b)) else float("nan")
    excludes_zero = lo > 0 or hi < 0
    exceeds_std = bool(d > larger_std) if not np.isnan(larger_std) else False
    return {"metric": metric, "d": d, "ci95": [lo, hi], "n_seeds_a": len(probs_a), "n_seeds_b": len(probs_b),
            "seed_std_a": std_a, "seed_std_b": std_b, "min_diff": min_diff,
            "supported": bool(d >= min_diff and excludes_zero and exceeds_std)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="glob of test_probs.npz files of the first model (one per seed)")
    ap.add_argument("--b", required=True, help="glob of test_probs.npz files of the second model")
    ap.add_argument("--ordinal", action="store_true", help="RetinaMNIST (adds the ordinal metrics)")
    ap.add_argument("--metric", default=METRIC, choices=["balanced_accuracy", "macro_f1"],
                    help="balanced_accuracy for H1 to H3 (min-diff 0.03); macro_f1 for H4 (use --min-diff 0.02)")
    ap.add_argument("--min-diff", type=float, default=MIN_DIFF)
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_RESAMPLES)
    a = ap.parse_args()
    ya, pa = load_runs(a.a)
    yb, pb = load_runs(a.b)
    if not np.array_equal(ya, yb):
        raise SystemExit("the two models were evaluated on different test labels")
    print(json.dumps(paired_comparison(ya, pa, pb, a.ordinal, a.min_diff, a.n_boot, a.metric), indent=1))


if __name__ == "__main__":
    main()
