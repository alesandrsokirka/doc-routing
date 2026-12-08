"""Confidence-based document routing, per-slice evaluation, and threshold sweeps."""

from __future__ import annotations

from typing import Any

import numpy as np

from docrouting.metrics import bootstrap_ci_coverage, wilson_interval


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


def _summarize_auto_mask(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    auto_mask: np.ndarray,
    *,
    with_ci: bool = False,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(y_true)
    auto_count = int(np.sum(auto_mask))
    human_review_count = int(n - auto_count)
    coverage = float(auto_count / n) if n > 0 else 0.0

    if auto_count > 0:
        auto_correct = int(np.sum(y_pred[auto_mask] == y_true[auto_mask]))
        auto_accuracy: float | None = float(auto_correct / auto_count)
    else:
        auto_correct = 0
        auto_accuracy = None

    out: dict[str, Any] = {
        "total_docs": int(n),
        "auto_count": auto_count,
        "human_review_count": human_review_count,
        "coverage": coverage,
        "auto_correct": auto_correct,
        "auto_accuracy": auto_accuracy,
    }
    if with_ci:
        cov_lo, cov_hi = bootstrap_ci_coverage(auto_mask, n_resamples=n_resamples, seed=seed)
        acc_lo, acc_hi = wilson_interval(auto_correct, auto_count)
        out["coverage_ci_95"] = [cov_lo, cov_hi]
        out["auto_accuracy_ci_95"] = [acc_lo, acc_hi] if acc_lo is not None else [None, None]
    return out


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
    *,
    eligible_mask: np.ndarray | None = None,
    with_ci: bool = False,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute auto-routed coverage, accuracy, human-review counts, and optional 95% CIs."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    confidences = np.asarray(confidences, dtype=np.float64)

    auto_mask = confidences >= float(threshold)
    if eligible_mask is not None:
        auto_mask = auto_mask & np.asarray(eligible_mask, dtype=bool)

    stats = _summarize_auto_mask(
        y_true,
        y_pred,
        auto_mask,
        with_ci=with_ci,
        n_resamples=n_resamples,
        seed=seed,
    )
    stats["threshold"] = float(threshold)
    return stats


def evaluate_per_slice_routing(
    y_true: np.ndarray,
    probs_text_slice: np.ndarray,
    probs_near_empty_slice: np.ndarray,
    is_near_empty: np.ndarray,
    threshold_text_slice: float,
    threshold_near_empty_slice: float,
    *,
    with_ci: bool = True,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Route text-bearing docs via Model C and near-empty docs via Model B's calibrator/threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probs_text_slice = np.asarray(probs_text_slice, dtype=np.float64)
    probs_near_empty_slice = np.asarray(probs_near_empty_slice, dtype=np.float64)
    ne_mask = np.asarray(is_near_empty, dtype=bool)

    effective_probs = np.where(ne_mask[:, None], probs_near_empty_slice, probs_text_slice)
    preds = effective_probs.argmax(axis=1)
    confs = confidence_top1(effective_probs)
    thresholds_per_doc = np.where(
        ne_mask,
        float(threshold_near_empty_slice),
        float(threshold_text_slice),
    )
    auto_mask = confs >= thresholds_per_doc

    overall = _summarize_auto_mask(
        y_true,
        preds,
        auto_mask,
        with_ci=with_ci,
        n_resamples=n_resamples,
        seed=seed,
    )
    overall["threshold_text_slice"] = float(threshold_text_slice)
    overall["threshold_near_empty_slice"] = float(threshold_near_empty_slice)

    # Slice breakdowns
    tb_mask = ~ne_mask
    overall["text_bearing_slice"] = _summarize_auto_mask(
        y_true[tb_mask],
        preds[tb_mask],
        auto_mask[tb_mask],
        with_ci=with_ci,
        n_resamples=n_resamples,
        seed=seed,
    )
    ne_stats = _summarize_auto_mask(
        y_true[ne_mask],
        preds[ne_mask],
        auto_mask[ne_mask],
        with_ci=with_ci,
        n_resamples=n_resamples,
        seed=seed,
    )
    ne_stats["overall_subset_accuracy"] = (
        float(np.mean(preds[ne_mask] == y_true[ne_mask])) if np.any(ne_mask) else None
    )
    overall["near_empty_slice"] = ne_stats
    return overall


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
    return [
        evaluate_at_threshold(y_true, y_pred, confidences, float(t), eligible_mask=eligible_mask)
        for t in grid
    ]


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


def per_class_per_slice_routing_summary(
    y_true: np.ndarray,
    probs_text_slice: np.ndarray,
    probs_near_empty_slice: np.ndarray,
    is_near_empty: np.ndarray,
    threshold_text_slice: float,
    threshold_near_empty_slice: float,
    class_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Compute per-class routing stats using per-slice thresholds & Wilson CIs."""
    y_true = np.asarray(y_true, dtype=np.int64)
    ne_mask = np.asarray(is_near_empty, dtype=bool)
    effective_probs = np.where(ne_mask[:, None], probs_near_empty_slice, probs_text_slice)
    y_pred = effective_probs.argmax(axis=1)
    confs = confidence_top1(effective_probs)
    thresholds_per_doc = np.where(
        ne_mask,
        float(threshold_near_empty_slice),
        float(threshold_text_slice),
    )
    auto_mask = confs >= thresholds_per_doc

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(class_names):
        cls_mask = y_true == idx
        total = int(np.sum(cls_mask))
        cls_auto = cls_mask & auto_mask
        auto_cnt = int(np.sum(cls_auto))
        review_cnt = int(total - auto_cnt)
        coverage = float(auto_cnt / total) if total > 0 else 0.0
        auto_correct = int(np.sum(y_pred[cls_auto] == y_true[cls_auto])) if auto_cnt > 0 else 0
        auto_acc = float(auto_correct / auto_cnt) if auto_cnt > 0 else None
        acc_lo, acc_hi = wilson_interval(auto_correct, auto_cnt)
        overall_acc = float(np.mean(y_pred[cls_mask] == y_true[cls_mask])) if total > 0 else None
        rows.append(
            {
                "label": name,
                "total": total,
                "auto_count": auto_cnt,
                "human_review_count": review_cnt,
                "coverage": coverage,
                "auto_correct": auto_correct,
                "auto_accuracy": auto_acc,
                "auto_accuracy_ci_95": [acc_lo, acc_hi] if acc_lo is not None else [None, None],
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
    with_ci: bool = True,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate routing outcome specifically on near-empty OCR documents."""
    mask = np.asarray(is_near_empty, dtype=bool)
    y_sub = np.asarray(y_true, dtype=np.int64)[mask]
    pred_sub = np.asarray(y_pred, dtype=np.int64)[mask]
    conf_sub = np.asarray(confidences, dtype=np.float64)[mask]
    eligible = np.ones(len(y_sub), dtype=bool) if allow_auto else np.zeros(len(y_sub), dtype=bool)
    stats = evaluate_at_threshold(
        y_sub,
        pred_sub,
        conf_sub,
        threshold,
        eligible_mask=eligible,
        with_ci=with_ci,
        n_resamples=n_resamples,
        seed=seed,
    )
    stats["overall_subset_accuracy"] = float(np.mean(pred_sub == y_sub)) if len(y_sub) > 0 else None
    return stats
