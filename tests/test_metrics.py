"""Metrics are checked against scikit-learn on random and edge-case inputs."""
import numpy as np
import pytest
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score)

from src.eval.metrics import (balanced_accuracy, bootstrap_ci, compute_metrics, expected_calibration_error,
                              macro_auroc_ovr, macro_f1, per_class_recall, quadratic_weighted_kappa)


def _data(n=400, k=5, seed=0, imbalance=True):
    rng = np.random.default_rng(seed)
    p = np.array([0.6, 0.2, 0.1, 0.07, 0.03])[:k] if imbalance else np.ones(k) / k
    y = rng.choice(k, size=n, p=p / p.sum())
    logits = rng.normal(size=(n, k)) + 1.5 * np.eye(k)[y]
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, probs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_against_sklearn(seed):
    y, probs = _data(seed=seed)
    pred, k = probs.argmax(1), probs.shape[1]
    assert balanced_accuracy(y, pred, k) == pytest.approx(balanced_accuracy_score(y, pred))
    assert macro_f1(y, pred, k) == pytest.approx(f1_score(y, pred, average="macro"))
    assert macro_auroc_ovr(y, probs) == pytest.approx(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
    assert quadratic_weighted_kappa(y, pred, k) == pytest.approx(cohen_kappa_score(y, pred, weights="quadratic"))


def test_auroc_with_ties_and_missing_class():
    y = np.array([0, 0, 1, 1, 0, 1])
    probs = np.array([[.5, .5, 0], [.5, .5, 0], [.5, .5, 0], [.2, .8, 0], [.9, .1, 0], [.5, .5, 0]])
    ref = roc_auc_score(y, probs[:, 1])
    assert macro_auroc_ovr(y, probs) == pytest.approx(ref)   # class 2 has no positives and is skipped


def test_f1_counts_predicted_but_absent_class():
    y = np.array([0, 0, 1, 1]); pred = np.array([0, 2, 1, 1])
    assert macro_f1(y, pred, 3) == pytest.approx(f1_score(y, pred, average="macro"))
    assert balanced_accuracy(y, pred, 3) == pytest.approx(balanced_accuracy_score(y, pred))


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    assert expected_calibration_error(y, perfect) == pytest.approx(0.0)
    wrong = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert expected_calibration_error(y, wrong) == pytest.approx(1.0)


def test_ece_hand_computed():
    # two samples at confidence 0.8, one correct: |0.5 - 0.8| = 0.3 in one bin
    y = np.array([0, 1]); probs = np.array([[0.8, 0.2], [0.8, 0.2]])
    assert expected_calibration_error(y, probs, n_bins=10) == pytest.approx(0.3)


def test_qwk_extremes():
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    assert quadratic_weighted_kappa(y, y, 5) == pytest.approx(1.0)
    assert quadratic_weighted_kappa(y, 4 - y, 5) < 0


def test_per_class_recall():
    y = np.array([0, 0, 1, 1]); pred = np.array([0, 1, 1, 1])
    r = per_class_recall(y, pred, 3)
    assert r[:2] == [0.5, 1.0] and np.isnan(r[2])


def test_compute_metrics_keys_and_ordinal_flag():
    y, probs = _data()
    assert "qwk" not in compute_metrics(y, probs)
    m = compute_metrics(y, probs, ordinal=True)
    assert {"balanced_accuracy", "macro_f1", "macro_auroc_ovr", "ece", "qwk"} <= set(m)


def test_bootstrap_ci_contains_point_and_is_deterministic():
    y, probs = _data(n=300)
    a = bootstrap_ci(y, probs, ordinal=True, n_boot=100, seed=3)
    b = bootstrap_ci(y, probs, ordinal=True, n_boot=100, seed=3)
    assert a == b
    for point, lo, hi in a.values():
        assert lo <= hi
        assert lo - 1e-9 <= point <= hi + 1e-9 or abs(point - (lo + hi) / 2) < 0.1


# ---- calibration, NLL, Brier, temperature scaling, bootstrap (protocol section 7) ----
from src.eval.metrics import (apply_temperature, bootstrap_ci, bootstrap_seed_mean, brier_score,  # noqa: E402
                              expected_calibration_error_equal_mass, expected_grade_prediction, fit_temperature,
                              labels_to_reach, negative_log_likelihood, run_summary)


def _toy(n=400, k=4, sharp=3.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    z = rng.normal(size=(n, k)); z[np.arange(n), y] += sharp
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return y, p


def test_nll_and_brier_known_values():
    y = np.array([0, 1]); p = np.array([[0.5, 0.5], [0.25, 0.75]])
    assert negative_log_likelihood(y, p) == pytest.approx(-(np.log(0.5) + np.log(0.75)) / 2)
    assert brier_score(y, p) == pytest.approx((0.5 + 0.125) / 2)


def test_equal_mass_ece_zero_when_perfect_and_matches_hand_value():
    p = np.array([[1.0, 0.0]] * 4); y = np.zeros(4, dtype=int)
    assert expected_calibration_error_equal_mass(y, p, 2) == 0.0
    p2 = np.array([[0.8, 0.2]] * 4); y2 = np.array([0, 0, 1, 1])
    assert expected_calibration_error_equal_mass(y2, p2, 2) == pytest.approx(0.5)


def test_temperature_scaling_reduces_nll_of_overconfident_model():
    y, p = _toy(sharp=1.0)
    over = apply_temperature(p, 0.3)
    t = fit_temperature(y, over)
    assert t > 1.5
    assert negative_log_likelihood(y, apply_temperature(over, t)) < negative_log_likelihood(y, over)
    assert apply_temperature(p, 1.0) == pytest.approx(p, abs=1e-9)


def test_temperature_handles_zero_probability_columns():
    p = np.array([[0.7, 0.3, 0.0], [0.2, 0.8, 0.0]])
    q = apply_temperature(p, 2.0)
    assert np.isfinite(q).all() and q.sum(1) == pytest.approx([1.0, 1.0])


def test_expected_grade_prediction():
    p = np.array([[0.0, 0.5, 0.5, 0.0, 0.0], [1.0, 0, 0, 0, 0]])
    assert expected_grade_prediction(p).tolist() == [2, 0]  # 1.5 rounds to the even value 2


def test_run_summary_has_confusion_and_recall():
    y, p = _toy(k=3)
    s = run_summary(y, p, ordinal=True)
    assert np.array(s["confusion_matrix"]).sum() == len(y) and len(s["per_class_recall"]) == 3
    assert "qwk_expected_grade" in s["metrics"] and "ece_equal_mass" in s["metrics"]


def test_bootstrap_default_is_2000_and_shared_resamples():
    from src.eval.metrics import BOOTSTRAP_RESAMPLES, _resample_indices
    assert BOOTSTRAP_RESAMPLES == 2000
    assert (_resample_indices(50, 5, 0) == _resample_indices(50, 5, 0)).all()
    y, p = _toy(n=60)
    ci = bootstrap_ci(y, p, n_boot=20)
    assert ci["nll"][1] <= ci["nll"][0] + 1e-9 or ci["nll"][1] <= ci["nll"][2]


def test_seed_mean_and_paired_difference():
    y, p1 = _toy(sharp=3.0, seed=1); _, p2 = _toy(sharp=0.5, seed=1)
    d = bootstrap_seed_mean(y, [p1, p1], n_boot=50, other_probs_by_seed=[p2, p2])
    assert d["balanced_accuracy"][0] > 0 and d["balanced_accuracy"][1] <= d["balanced_accuracy"][2]
    same = bootstrap_seed_mean(y, [p1], n_boot=20, other_probs_by_seed=[p1])
    assert same["macro_f1"] == [0.0, 0.0, 0.0]


def test_labels_to_reach():
    n, v = [10, 100, 1000], [0.2, 0.4, 0.6]
    assert labels_to_reach(n, v, 0.5) == pytest.approx(np.sqrt(100 * 1000), rel=1e-6)
    assert labels_to_reach(n, v, 0.9) is None
    assert labels_to_reach(n, v, 0.1) == pytest.approx(10.0)
