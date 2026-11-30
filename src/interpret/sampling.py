"""Fixed, stratified selection of test images for the interpretability analysis (protocol section 9)."""
from __future__ import annotations

import numpy as np


def stratified_sample(labels: np.ndarray, n_total: int = 100, min_per_class: int = 10, seed: int = 0) -> np.ndarray:
    """Indices of ``n_total`` images with at least ``min_per_class`` per class (capped by class size).

    The first ``min_per_class`` per class are drawn at random; the remainder is drawn at random from the images
    not yet chosen, so larger classes contribute more. The result depends only on ``labels`` and ``seed``.
    """
    labels = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    chosen = []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        chosen.append(idx[:min_per_class])
    chosen = np.concatenate(chosen)
    rest = np.setdiff1d(np.arange(len(labels)), chosen)
    extra = rng.choice(rest, size=max(0, min(n_total - len(chosen), len(rest))), replace=False)
    return np.sort(np.concatenate([chosen, extra]))
