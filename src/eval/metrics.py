"""Classification metrics with bootstrap confidence intervals (NumPy only; tested against scikit-learn).

``probs`` is an (N, K) array of class probabilities and ``y`` an (N,) integer array.
Classes absent from ``y`` are skipped in the macro averages (recall, AUROC) and counted as
zero-support in macro-F1 only when predicted, matching ``labels=present classes`` conventions below.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.stats import rankdata


def confusion_matrix(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y), np.asarray(pred)), 1)
    return cm


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Mean per-class recall over classes present in ``y``."""
    cm = confusion_matrix(y, pred, n_classes)
    support = cm.sum(axis=1)
    present = support > 0
    return float((np.diag(cm)[present] / support[present]).mean())


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Macro F1 over classes present in ``y`` or ``pred`` (F1 = 0 when precision and recall are 0)."""
    cm = confusion_matrix(y, pred, n_classes)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    present = denom > 0
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1[present].mean())


def macro_auroc_ovr(y: np.ndarray, probs: np.ndarray) -> float:
    """One-vs-rest AUROC averaged over classes with both positives and negatives (rank formula, ties averaged)."""
    y = np.asarray(y)
    aucs = []
    for k in range(probs.shape[1]):
        pos = y == k
        n_pos, n_neg = int(pos.sum()), int((~pos).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = rankdata(probs[:, k])
        aucs.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return float(np.mean(aucs)) if aucs else float("nan")


def quadratic_weighted_kappa(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Cohen's kappa with quadratic weights (ordinal grades 0..n_classes-1)."""
    cm = confusion_matrix(y, pred, n_classes).astype(float)
    n = cm.sum()
    idx = np.arange(n_classes)
    w = (idx[:, None] - idx[None, :]) ** 2 / (n_classes - 1) ** 2
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    denom = (w * expected).sum()
    return float(1.0 - (w * cm).sum() / denom) if denom > 0 else float("nan")


def expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_id = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bin_id == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def per_class_recall(y: np.ndarray, pred: np.ndarray, n_classes: int) -> list:
    cm = confusion_matrix(y, pred, n_classes)
    support = cm.sum(axis=1)
    return [float(cm[k, k] / support[k]) if support[k] else float("nan") for k in range(n_classes)]


def expected_calibration_error_equal_mass(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-mass bins (each bin holds about N / n_bins samples, sorted by confidence)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y)).astype(float)
    order = np.argsort(conf, kind="stable")
    ece = 0.0
    for idx in np.array_split(order, min(n_bins, len(order))):
        if len(idx):
            ece += len(idx) / len(order) * abs(correct[idx].mean() - conf[idx].mean())
    return float(ece)


def negative_log_likelihood(y: np.ndarray, probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs[np.arange(len(y)), np.asarray(y)], eps, 1.0)
    return float(-np.log(p).mean())


def brier_score(y: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of the squared distance to the one-hot label."""
    onehot = np.eye(probs.shape[1])[np.asarray(y)]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def expected_grade_prediction(probs: np.ndarray) -> np.ndarray:
    """Ordinal secondary prediction: softmax expectation of the grade, rounded to the nearest grade."""
    grades = np.arange(probs.shape[1])
    return np.clip(np.rint((probs * grades).sum(axis=1)), 0, probs.shape[1] - 1).astype(np.int64)


def apply_temperature(probs: np.ndarray, temperature: float, eps: float = 1e-12) -> np.ndarray:
    """Rescale probabilities as softmax(log p / T). Equal to rescaling the logits because softmax is shift invariant."""
    z = np.log(np.clip(probs, eps, 1.0)) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(y: np.ndarray, probs: np.ndarray, bounds: tuple = (0.05, 20.0)) -> float:
    """Temperature minimising NLL on (y, probs); a 1-d bounded search on log T."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(y).reshape(-1)
    res = minimize_scalar(lambda t: negative_log_likelihood(y, apply_temperature(probs, float(np.exp(t)))),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    return float(np.exp(res.x))


def compute_metrics(y: np.ndarray, probs: np.ndarray, ordinal: bool = False) -> dict:
    y = np.asarray(y).reshape(-1)
    k = probs.shape[1]
    pred = probs.argmax(axis=1)
    out = {
        "balanced_accuracy": balanced_accuracy(y, pred, k),
        "macro_f1": macro_f1(y, pred, k),
        "macro_auroc_ovr": macro_auroc_ovr(y, probs),
        "ece": expected_calibration_error(y, probs),
        "ece_equal_mass": expected_calibration_error_equal_mass(y, probs),
        "nll": negative_log_likelihood(y, probs),
        "brier": brier_score(y, probs),
        "accuracy": float((pred == y).mean()),
    }
    if ordinal:
        out["qwk"] = quadratic_weighted_kappa(y, pred, k)
        out["qwk_expected_grade"] = quadratic_weighted_kappa(y, expected_grade_prediction(probs), k)
    return out


def run_summary(y: np.ndarray, probs: np.ndarray, ordinal: bool = False) -> dict:
    """Point metrics plus per-class recall and the confusion matrix (required for every run)."""
    y = np.asarray(y).reshape(-1)
    pred = probs.argmax(axis=1)
    k = probs.shape[1]
    return {"metrics": compute_metrics(y, probs, ordinal), "per_class_recall": per_class_recall(y, pred, k),
            "confusion_matrix": confusion_matrix(y, pred, k).tolist()}


BOOTSTRAP_RESAMPLES = 2000


def _resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """Same (n_boot, n) index matrix for equal n and seed, so all models share the resamples."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(y: np.ndarray, probs: np.ndarray, ordinal: bool = False, n_boot: int = BOOTSTRAP_RESAMPLES,
                 alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap over test images. Returns {metric: [point, low, high]}."""
    y = np.asarray(y).reshape(-1)
    point = compute_metrics(y, probs, ordinal)
    draws = {m: [] for m in point}
    for idx in _resample_indices(len(y), n_boot, seed):
        for m, v in compute_metrics(y[idx], probs[idx], ordinal).items():
            draws[m].append(v)
    out = {}
    for m, vals in draws.items():
        lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[m] = [point[m], float(lo), float(hi)]
    return out


def bootstrap_seed_mean(y: np.ndarray, probs_by_seed: Sequence[np.ndarray], metrics: Sequence[str] = ("balanced_accuracy", "macro_f1"),
                        ordinal: bool = False, n_boot: int = BOOTSTRAP_RESAMPLES, alpha: float = 0.05,
                        seed: int = 0, other_probs_by_seed: Optional[Sequence[np.ndarray]] = None) -> dict:
    """95 % interval of the seed-mean of each metric, or of the paired difference (first minus other) if given.

    One resample of test images is applied to every seed and model.
    """
    y = np.asarray(y).reshape(-1)

    def seed_mean(idx, plist):
        vals = [compute_metrics(y[idx], p[idx], ordinal) for p in plist]
        return {m: float(np.mean([v[m] for v in vals])) for m in metrics}

    full = np.arange(len(y))
    point = seed_mean(full, probs_by_seed)
    if other_probs_by_seed is not None:
        o = seed_mean(full, other_probs_by_seed)
        point = {m: point[m] - o[m] for m in metrics}
    draws = {m: [] for m in metrics}
    for idx in _resample_indices(len(y), n_boot, seed):
        v = seed_mean(idx, probs_by_seed)
        if other_probs_by_seed is not None:
            w = seed_mean(idx, other_probs_by_seed)
            v = {m: v[m] - w[m] for m in metrics}
        for m in metrics:
            draws[m].append(v[m])
    return {m: [point[m], *map(float, np.nanpercentile(draws[m], [100 * alpha / 2, 100 * (1 - alpha / 2)]))]
            for m in metrics}


def labels_to_reach(n_labels: Sequence[float], values: Sequence[float], level: float) -> Optional[float]:
    """Labels needed to reach ``level``: linear interpolation of value against log(n_labels); None if not reached."""
    x, v = np.log(np.asarray(n_labels, dtype=float)), np.asarray(values, dtype=float)
    if v[0] >= level:
        return float(np.exp(x[0]))
    for i in range(1, len(v)):
        if v[i] >= level:
            t = (level - v[i - 1]) / (v[i] - v[i - 1])
            return float(np.exp(x[i - 1] + t * (x[i] - x[i - 1])))
    return None
