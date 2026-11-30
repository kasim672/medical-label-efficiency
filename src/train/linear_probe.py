"""Logistic-regression linear probe on frozen features (protocol section 6).

Primary analysis: multinomial L2 logistic regression, inverse regularisation strength C = 1.0, L-BFGS,
at most 1,000 iterations, features standardised with the statistics of the labelled training subset.
C is not tuned. The secondary analysis (``select_C``) picks C from {0.01, 0.1, 1, 10} on the validation
subset and is reported as using more labels than the training fraction.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.eval.metrics import macro_f1

PRIMARY_C = 1.0
SECONDARY_C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass
class ProbeResult:
    C: float
    mean: np.ndarray
    std: np.ndarray
    clf: LogisticRegression
    n_classes: int
    grid_val_macro_f1: Optional[dict] = None

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return full_proba(self.clf, (x - self.mean) / self.std, self.n_classes)


def full_proba(clf: LogisticRegression, x: np.ndarray, n_classes: int) -> np.ndarray:
    """Probabilities with one column per class, zero for classes absent from the training subset."""
    out = np.zeros((len(x), n_classes))
    out[:, clf.classes_] = clf.predict_proba(x)
    return out


def fit_probe(x_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, C: float = PRIMARY_C,
              class_weight: Optional[str] = None, standardise: bool = True, max_iter: int = 1000,
              seed: int = 0) -> ProbeResult:
    """Fit one probe. ``class_weight`` is None or 'balanced' (inverse class frequency in the subset)."""
    mean = x_tr.mean(0) if standardise else np.zeros(x_tr.shape[1])
    std = (x_tr.std(0) + 1e-6) if standardise else np.ones(x_tr.shape[1])
    clf = LogisticRegression(C=C, class_weight=class_weight, solver="lbfgs", max_iter=max_iter, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit((x_tr - mean) / std, y_tr)
    return ProbeResult(C, mean, std, clf, n_classes)


def select_C(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, n_classes: int,
             grid: Sequence[float] = SECONDARY_C_GRID, **kw) -> ProbeResult:
    """Secondary analysis: C chosen on validation macro-F1 (ties go to the smaller C, the stronger penalty)."""
    best, scores = None, {}
    for c in sorted(grid):
        res = fit_probe(x_tr, y_tr, n_classes, C=c, **kw)
        s = macro_f1(y_val, res.predict_proba(x_val).argmax(1), n_classes)
        scores[float(c)] = s
        if best is None or s > best[0]:
            best = (s, res)
    best[1].grid_val_macro_f1 = scores
    return best[1]
