"""
evaluation/metrics.py
---------------------
Statistical evaluation functions for binary classifier comparison.

Includes:
  - ROC and Precision-Recall curve computation
  - Calibration analysis (reliability diagrams)
  - Brier score (proper scoring rule for probabilistic classifiers)
  - Youden's J statistic for optimal threshold selection
  - Bootstrap confidence intervals for AUC
  - DeLong-style test (via bootstrap) for pairwise AUC comparison

Clinical note on threshold selection:
  Youden's J = Sensitivity + Specificity - 1, maximised at the point that
  balances sensitivity and specificity. In practice, clinicians may prefer
  higher sensitivity (fewer missed cases) at the cost of specificity.
"""

import numpy as np
from typing import Tuple
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score, brier_score_loss,
)

from sklearn.calibration import calibration_curve
# ── Constants ────────────────────────────────────────────────────────────────
N_BOOTSTRAP = 1000
RANDOM_STATE = 42
CALIBRATION_BINS = 10


def compute_roc(
    labels: np.ndarray,
    probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes the ROC curve and AUC score.

    Args:
        labels: True binary labels.
        probs:  Predicted probabilities for the positive class.

    Returns:
        fpr, tpr, thresholds, auc_score
    """
    fpr, tpr, thresholds = roc_curve(labels, probs)
    auc_score = auc(fpr, tpr)
    return fpr, tpr, thresholds, auc_score


def compute_pr(
    labels: np.ndarray,
    probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes the Precision-Recall curve and Average Precision score.

    Average Precision (AP) = area under the PR curve, weighted by changes
    in recall — a better metric than AUC-ROC for imbalanced datasets.

    Args:
        labels: True binary labels.
        probs:  Predicted probabilities for the positive class.

    Returns:
        precision, recall, thresholds, ap_score
    """
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    ap_score = average_precision_score(labels, probs)
    return precision, recall, thresholds, ap_score


def compute_calibration(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bins: int = CALIBRATION_BINS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes calibration curve (reliability diagram) data.

    A well-calibrated model has fraction_of_positives ≈ mean_predicted_value
    across all probability bins.

    Args:
        labels: True binary labels.
        probs:  Predicted probabilities.
        n_bins: Number of equal-width bins.

    Returns:
        fraction_of_positives: Actual proportion of positives per bin.
        mean_predicted_value:  Mean predicted probability per bin.
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        labels, probs, n_bins=n_bins, strategy="uniform"
    )
    return fraction_of_positives, mean_predicted_value


def compute_brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """
    Computes the Brier score (mean squared error of probability estimates).

    Lower is better. A naïve classifier that always predicts the prevalence
    has a Brier score equal to p*(1-p) where p is the prevalence.

    Args:
        labels: True binary labels.
        probs:  Predicted probabilities.

    Returns:
        Brier score as a float.
    """
    return float(brier_score_loss(labels, probs))


def compute_youden_threshold(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
) -> float:
    """
    Finds the decision threshold that maximises Youden's J statistic.

    Youden's J = Sensitivity + Specificity - 1 = TPR - FPR
    This is the point on the ROC curve farthest from the diagonal.

    Args:
        fpr:        False Positive Rate array from roc_curve().
        tpr:        True Positive Rate array from roc_curve().
        thresholds: Threshold array from roc_curve().

    Returns:
        Optimal threshold as a float.
    """
    j_scores = tpr - fpr
    optimal_idx = int(np.argmax(j_scores))
    return float(thresholds[optimal_idx])


def bootstrap_auc_ci(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
) -> Tuple[float, float]:
    """
    Computes 95% bootstrap confidence interval for AUC-ROC.

    Resamples with replacement n_bootstrap times, computing AUC each time.
    Returns the 2.5th and 97.5th percentiles.

    Args:
        labels:      True binary labels.
        probs:       Predicted probabilities.
        n_bootstrap: Number of bootstrap iterations.

    Returns:
        (ci_lower, ci_upper) — 95% confidence interval bounds.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    auc_scores = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(labels), size=len(labels))
        boot_labels = labels[idx]
        boot_probs  = probs[idx]

        # Skip degenerate samples with only one class
        if len(np.unique(boot_labels)) < 2:
            continue

        _, _, _, a = compute_roc(boot_labels, boot_probs)
        auc_scores.append(a)

    if len(auc_scores) == 0:
        return 0.5, 0.5

    return float(np.percentile(auc_scores, 2.5)), float(np.percentile(auc_scores, 97.5))


def delong_test(
    labels: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
) -> float:
    """
    Bootstrap-based approximation of the DeLong test for comparing two AUCs.

    The DeLong test asks: is there a statistically significant difference
    between the AUC of model A and model B on the same patient population?

    Implemented via bootstrap: resample labels/probs pairs, compute the
    AUC difference each time, then derive a two-sided p-value from the
    bootstrap distribution.

    Args:
        labels:      True binary labels (shared by both models).
        probs_a:     Predicted probabilities from model A.
        probs_b:     Predicted probabilities from model B.
        n_bootstrap: Number of bootstrap iterations.

    Returns:
        Two-sided p-value as a float.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    diff_scores = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(labels), size=len(labels))
        bl  = labels[idx]
        ba  = probs_a[idx]
        bb  = probs_b[idx]

        if len(np.unique(bl)) < 2:
            continue

        _, _, _, auc_a = compute_roc(bl, ba)
        _, _, _, auc_b = compute_roc(bl, bb)
        diff_scores.append(auc_a - auc_b)

    if len(diff_scores) == 0:
        return 1.0

    diff_arr = np.array(diff_scores)
    # Two-sided p-value: proportion of bootstrap samples where the
    # difference is at least as extreme as zero (null hypothesis: equal AUCs)
    observed_diff = compute_roc(labels, probs_a)[3] - compute_roc(labels, probs_b)[3]
    p_value = float(np.mean(np.abs(diff_arr) >= np.abs(observed_diff)))
    return max(p_value, 1.0 / n_bootstrap)  # floor to avoid exact zero


def compute_threshold_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict:
    """
    Computes Sensitivity, Specificity, PPV, NPV at a given sthreshold.

    Clinical definitions:
      Sensitivity (Recall): P(test+ | disease+) — ability to detect disease
      Specificity:          P(test- | disease-) — ability to rule out disease
      PPV:                  P(disease+ | test+) — positive predictive value
      NPV:                  P(disease- | test-) — negative predictive value

    Args:
        labels:    True binary labels.
        probs:     Predicted probabilities.
        threshold: Decision boundary.

    Returns:
        Dict with keys: sensitivity, specificity, ppv, npv, tp, fp, tn, fn
    """
    preds = (probs >= threshold).astype(int)

    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv         = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }