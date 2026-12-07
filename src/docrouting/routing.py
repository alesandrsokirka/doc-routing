"""Confidence-based document routing, threshold sweeps, and per-class analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def confidence_top1(probs: np.ndarray) -> np.ndarray:
    """Return top-1 predicted probability per sample."""
    probs = np.asarray(probs, dtype=np.float64)
    return np.max(probs, axis=1)


def confidence_margin(probs: np.ndarray) -> np.ndarray:
    """Return top-1 minus top-2 probability margin per sample."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape[1] < 2:
        return probs[:, 0]
    part = np.partition(probs, -2, axis=1)
    return part[:, -1] - part[:, -2]


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    *,
    eligible_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute auto-routed coverage, accuracy, and human-review counts at threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confidences = np.asarray(confidences, dtype=np.float64)
    n = len(y_true)

    auto_mask = confidences >= float(threshold)
    if eligible_mask is not None:
        auto_mask = auto_mask & np.asarray(eligible_mask, dtype=bool)

    auto_count = int(np.sum(auto_mask))
    human_review_count = int(n - auto_count)
    coverage = float(auto_count / n) if n > 0 else 0.0
    if auto_count > 0:
        auto_correct = int(np.sum(y_pred[auto_mask] == y_true[auto_mask]))
        auto_accuracy: float | None = float(auto_correct / auto_count)
    else:
        auto_correct = 0
        auto_accuracy = None

    return {
        "threshold": float(threshold),
        "total_docs": int(n),
        "auto_count": auto_count,
        "human_review_count": human_review_count,
        "coverage": coverage,
        "auto_correct": auto_correct,
        "auto_accuracy": auto_accuracy,
    }


def coverage_accuracy_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    *,
    eligible_mask: np.ndarray | None = None,
    thresholds: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Sweep confidence thresholds and record coverage + auto-routed accuracy."""
    grid = (
        np.round(np.linspace(0.05, 0.99, 95), 4)
        if thresholds is None
        else np.asarray(thresholds, dtype=np.float64)
    )
    points: list[dict[str, Any]] = []
    for t in grid:
        point = evaluate_at_threshold(
            y_true,
            y_pred,
            confidences,
            float(t),
            eligible_mask=eligible_mask,
        )
        points.append(point)
    return points


def select_threshold_for_target_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    target_accuracy: float,
    *,
    eligible_mask: np.ndarray | None = None,
    min_auto_docs: int = 20,
) -> dict[str, Any]:
    """Select the lowest threshold on validation achieving >= target_accuracy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confidences = np.asarray(confidences, dtype=np.float64)

    elig = np.ones(len(y_true), dtype=bool) if eligible_mask is None else np.asarray(eligible_mask, dtype=bool)
    eligible_confs = confidences[elig]
    if len(eligible_confs) == 0:
        return {
            "target_accuracy": float(target_accuracy),
            "threshold": 1.0,
            "val_coverage": 0.0,
            "val_auto_count": 0,
            "val_accuracy": None,
            "target_achieved": False,
        }

    candidates = np.unique(np.round(np.concatenate([eligible_confs, np.linspace(0.05, 0.999, 200)]), 6))
    candidates.sort()

    best_achieving: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for t in candidates:
        stats = evaluate_at_threshold(y_true, y_pred, confidences, float(t), eligible_mask=elig)
        if stats["auto_count"] < min_auto_docs or stats["auto_accuracy"] is None:
            continue
        if best_fallback is None or (stats["auto_accuracy"], stats["coverage"]) > (
            best_fallback["val_accuracy"],
            best_fallback["val_coverage"],
        ):
            best_fallback = {
                "target_accuracy": float(target_accuracy),
                "threshold": float(t),
                "val_coverage": float(stats["coverage"]),
                "val_auto_count": int(stats["auto_count"]),
                "val_accuracy": float(stats["auto_accuracy"]),
                "target_achieved": False,
            }
        if float(stats["auto_accuracy"]) >= float(target_accuracy):
            best_achieving = {
                "target_accuracy": float(target_accuracy),
                "threshold": float(t),
                "val_coverage": float(stats["coverage"]),
                "val_auto_count": int(stats["auto_count"]),
                "val_accuracy": float(stats["auto_accuracy"]),
                "target_achieved": True,
            }
            break

    if best_achieving is not None:
        return best_achieving
    if best_fallback is not None:
        return best_fallback
    return {
        "target_accuracy": float(target_accuracy),
        "threshold": 1.0,
        "val_coverage": 0.0,
        "val_auto_count": 0,
        "val_accuracy": None,
        "target_achieved": False,
    }


def per_class_routing_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    class_names: tuple[str, ...],
    *,
    eligible_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute per-class total, auto-routed count, coverage, accuracy, and review count."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confidences = np.asarray(confidences, dtype=np.float64)
    auto_mask = confidences >= float(threshold)
    if eligible_mask is not None:
        auto_mask = auto_mask & np.asarray(eligible_mask, dtype=bool)

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(class_names):
        cls_mask = y_true == idx
        total = int(np.sum(cls_mask))
        cls_auto = cls_mask & auto_mask
        auto_cnt = int(np.sum(cls_auto))
        review_cnt = int(total - auto_cnt)
        coverage = float(auto_cnt / total) if total > 0 else 0.0
        auto_acc = float(np.mean(y_pred[cls_auto] == y_true[cls_auto])) if auto_cnt > 0 else None
        overall_acc = float(np.mean(y_pred[cls_mask] == y_true[cls_mask])) if total > 0 else None
        rows.append(
            {
                "label": name,
                "total": total,
                "auto_count": auto_cnt,
                "human_review_count": review_cnt,
                "coverage": coverage,
                "auto_accuracy": auto_acc,
                "overall_accuracy": overall_acc,
            }
        )
    return rows


def evaluate_near_empty_routing(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    is_near_empty: np.ndarray,
    threshold: float,
    *,
    allow_auto: bool = True,
) -> dict[str, Any]:
    """Evaluate routing outcome specifically on near-empty OCR documents."""
    mask = np.asarray(is_near_empty, dtype=bool)
    y_sub = np.asarray(y_true, dtype=np.int64)[mask]
    pred_sub = np.asarray(y_pred, dtype=np.int64)[mask]
    conf_sub = np.asarray(confidences, dtype=np.float64)[mask]
    eligible = np.ones(len(y_sub), dtype=bool) if allow_auto else np.zeros(len(y_sub), dtype=bool)
    stats = evaluate_at_threshold(y_sub, pred_sub, conf_sub, threshold, eligible_mask=eligible)
    stats["overall_subset_accuracy"] = float(np.mean(pred_sub == y_sub)) if len(y_sub) > 0 else None
    return stats
