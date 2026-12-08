"""Classification, Brier score, calibration error, and confidence interval metrics."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss


def wilson_interval(
    k: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float | None, float | None]:
    """Compute the 95% Wilson score confidence interval for k successes in n trials."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return float(low), float(high)


def bootstrap_ci_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile bootstrap intervals for accuracy and macro-F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n = len(y_true)
    if n == 0:
        return {"accuracy": (0.0, 0.0), "macro_f1": (0.0, 0.0)}

    rng = np.random.default_rng(seed)
    accs = np.empty(n_resamples, dtype=np.float64)
    f1s = np.empty(n_resamples, dtype=np.float64)
    labels = np.unique(y_true)

    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        accs[b] = float(np.mean(yt == yp))
        f1s[b] = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))

    return {
        "accuracy": (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))),
        "macro_f1": (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))),
    }


def bootstrap_ci_coverage(
    auto_mask: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap interval for routing automation coverage."""
    mask = np.asarray(auto_mask, dtype=np.float64)
    n = len(mask)
    if n == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    covs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        covs[b] = float(np.mean(mask[idx]))
    return float(np.percentile(covs, 2.5)), float(np.percentile(covs, 97.5))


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
    *,
    n_bins: int = 15,
    with_ci: bool = False,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float | list[float]]:
    """Compute accuracy, macro-F1, Brier score, ECE, log-loss, and optional 95% CIs."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = probs.argmax(axis=1)
    clipped = np.clip(probs, 1e-12, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    result: dict[str, float | list[float]] = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, labels=np.unique(y_true), average="macro", zero_division=0)),
        "brier_score": multiclass_brier_score(y_true, probs),
        "ece": expected_calibration_error(y_true, probs, n_bins=n_bins),
        "log_loss": float(log_loss(y_true, clipped, labels=list(range(probs.shape[1])))),
    }
    if with_ci:
        cis = bootstrap_ci_classification(y_true, preds, n_resamples=n_resamples, seed=seed)
        result["accuracy_ci_95"] = [cis["accuracy"][0], cis["accuracy"][1]]
        result["macro_f1_ci_95"] = [cis["macro_f1"][0], cis["macro_f1"][1]]
    return result
