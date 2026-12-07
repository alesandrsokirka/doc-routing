"""Classification, Brier score, and calibration error metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score: mean_i sum_k (p_ik - y_ik)^2."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> list[dict[str, float | int]]:
    """Compute equal-width confidence bins for ECE and reliability diagrams."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        low, high = float(edges[idx]), float(edges[idx + 1])
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": 0,
                    "mean_confidence": (low + high) / 2.0,
                    "accuracy": 0.0,
                }
            )
        else:
            bins.append(
                {
                    "bin_low": low,
                    "bin_high": high,
                    "count": count,
                    "mean_confidence": float(np.mean(confidences[mask])),
                    "accuracy": float(np.mean(correct[mask])),
                }
            )
    return bins


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over equal-width bins."""
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = reliability_bins(y_true, probs, n_bins=n_bins)
    ece = 0.0
    for b in bins:
        count = int(b["count"])
        if count > 0:
            ece += (count / n) * abs(float(b["accuracy"]) - float(b["mean_confidence"]))
    return float(ece)


def classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute accuracy, macro-F1, Brier score, ECE, and log-loss."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = probs.argmax(axis=1)
    clipped = np.clip(probs, 1e-12, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "brier_score": multiclass_brier_score(y_true, probs),
        "ece": expected_calibration_error(y_true, probs, n_bins=n_bins),
        "log_loss": float(log_loss(y_true, clipped, labels=list(range(probs.shape[1])))),
    }
