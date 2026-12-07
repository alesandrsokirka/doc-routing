"""End-to-end training (train+val only) and single-shot test evaluation orchestration."""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix

from docrouting.config import DocRoutingConfig
from docrouting.embeddings import extract_embeddings
from docrouting.fetch import RVL_CDIP_CLASSES
from docrouting.metrics import classification_metrics, reliability_bins
from docrouting.models import (
    ImageModelWrapper,
    LateFusionModel,
    MulticlassProbCalibrator,
    TextModelWrapper,
    TextSample,
    oof_calibrate,
)
from docrouting.routing import (
    confidence_margin,
    confidence_top1,
    coverage_accuracy_curve,
    evaluate_at_threshold,
    evaluate_near_empty_routing,
    per_class_routing_summary,
    select_threshold_for_target_accuracy,
)
from docrouting.splits import create_splits, load_splits

logger = logging.getLogger(__name__)

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(RVL_CDIP_CLASSES)}


@dataclass(frozen=True)
class SplitDataset:
    """Aligned features and labels for a single split (train, val, or test)."""

    doc_ids: list[str]
    y: np.ndarray
    text_sample: TextSample
    embeddings: np.ndarray


def _load_joined_datasets(
    config: DocRoutingConfig,
    splits_map: dict[str, str],
    emb_map: dict[tuple[str, str], np.ndarray],
) -> dict[str, SplitDataset]:
    with config.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    ocr_table = pq.read_table(config.ocr_cache_path)
    ocr_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["doc_id"]), str(r["sha256"])): r for r in ocr_table.to_pylist()
    }

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for m_row in manifest_rows:
        doc_id = m_row["doc_id"]
        eval_split = splits_map[doc_id]
        key = (doc_id, m_row["sha256"])
        ocr_row = ocr_by_key.get(key)
        emb = emb_map.get(key)
        if ocr_row is None or emb is None:
            raise RuntimeError(f"Missing OCR or embedding cache entry for {key}")
        buckets[eval_split].append(
            {
                "doc_id": doc_id,
                "y": CLASS_TO_IDX[m_row["label"]],
                "text": str(ocr_row["text"]),
                "char_count": int(ocr_row["char_count"]),
                "ocr_conf": (
                    float(ocr_row["ocr_mean_confidence"])
                    if ocr_row["ocr_mean_confidence"] is not None
                    else float("nan")
                ),
                "is_near_empty": bool(ocr_row["is_near_empty"]),
                "embedding": emb,
            }
        )

    datasets: dict[str, SplitDataset] = {}
    for split_name, items in buckets.items():
        datasets[split_name] = SplitDataset(
            doc_ids=[x["doc_id"] for x in items],
            y=np.array([x["y"] for x in items], dtype=np.int64),
            text_sample=TextSample(
                texts=[x["text"] for x in items],
                char_counts=np.array([x["char_count"] for x in items], dtype=np.float64),
                ocr_confidences=np.array([x["ocr_conf"] for x in items], dtype=np.float64),
                is_near_empty=np.array([x["is_near_empty"] for x in items], dtype=bool),
            ),
            embeddings=np.vstack([x["embedding"] for x in items]).astype(np.float32),
        )
    return datasets


def _confidence_signal_comparison(
    y_val: np.ndarray,
    probs_cal: np.ndarray,
    *,
    eligible_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare top1 probability vs top1-top2 margin on validation."""
    preds = probs_cal.argmax(axis=1)
    top1_scores = confidence_top1(probs_cal)
    margin_scores = confidence_margin(probs_cal)

    out: dict[str, Any] = {}
    for name, scores in (("top1", top1_scores), ("margin", margin_scores)):
        s95 = select_threshold_for_target_accuracy(
            y_val, preds, scores, 0.95, eligible_mask=eligible_mask
        )
        s98 = select_threshold_for_target_accuracy(
            y_val, preds, scores, 0.98, eligible_mask=eligible_mask
        )
        out[name] = {"target_95": s95, "target_98": s98}
    return out


def run_train(config: DocRoutingConfig) -> dict[str, Any]:
    """Fit Models A, B, C on train, calibrate & pick thresholds strictly on val."""
    t_start = time.monotonic()

    split_counts = create_splits(
        config.manifest_path,
        config.splits_path,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )
    splits_map = load_splits(config.splits_path)

    with config.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    emb_map, emb_stats = extract_embeddings(
        manifest_rows,
        config.embeddings_cache_path,
        batch_size=config.embedding_batch_size,
    )
    datasets = _load_joined_datasets(config, splits_map, emb_map)
    train_ds = datasets["train"]
    val_ds = datasets["val"]

    # 1. Model A (Text + Meta): fit on train, select C on val
    t_a0 = time.monotonic()
    best_a: TextModelWrapper | None = None
    best_a_c = 2.0
    best_a_val_probs: np.ndarray | None = None
    best_a_loss = float("inf")
    for c_reg in (0.5, 1.0, 2.0, 5.0):
        candidate = TextModelWrapper(c_reg=c_reg).fit(train_ds.text_sample, train_ds.y)
        val_probs = candidate.predict_proba(val_ds.text_sample)
        loss = classification_metrics(val_ds.y, val_probs)["log_loss"]
        if loss < best_a_loss:
            best_a_loss = loss
            best_a_c = c_reg
            best_a = candidate
            best_a_val_probs = val_probs
    assert best_a is not None and best_a_val_probs is not None
    train_a_seconds = round(time.monotonic() - t_a0, 3)

    # 2. Model B (Image ResNet-18 embeddings): fit on train, select C on val
    t_b0 = time.monotonic()
    best_b: ImageModelWrapper | None = None
    best_b_c = 0.1
    best_b_val_probs: np.ndarray | None = None
    best_b_loss = float("inf")
    for c_reg in (0.01, 0.05, 0.1, 0.5, 1.0):
        candidate_b = ImageModelWrapper(c_reg=c_reg).fit(train_ds.embeddings, train_ds.y)
        val_probs_b = candidate_b.predict_proba(val_ds.embeddings)
        loss_b = classification_metrics(val_ds.y, val_probs_b)["log_loss"]
        if loss_b < best_b_loss:
            best_b_loss = loss_b
            best_b_c = c_reg
            best_b = candidate_b
            best_b_val_probs = val_probs_b
    assert best_b is not None and best_b_val_probs is not None
    train_b_seconds = round(time.monotonic() - t_b0, 3)

    # 3. Model C (Late Fusion): select weight + near-empty fallback on val
    t_c0 = time.monotonic()
    best_fusion: LateFusionModel | None = None
    best_c_val_probs: np.ndarray | None = None
    best_c_loss = float("inf")
    for fallback in (True, False):
        for weight in np.linspace(0.0, 1.0, 21):
            fusion = LateFusionModel(
                text_weight=round(float(weight), 2),
                near_empty_fallback_to_image=fallback,
            )
            val_probs_c = fusion.predict_proba(
                best_a_val_probs,
                best_b_val_probs,
                is_near_empty=val_ds.text_sample.is_near_empty,
            )
            loss_c = classification_metrics(val_ds.y, val_probs_c)["log_loss"]
            if loss_c < best_c_loss:
                best_c_loss = loss_c
                best_fusion = fusion
                best_c_val_probs = val_probs_c
    assert best_fusion is not None and best_c_val_probs is not None
    train_c_seconds = round(time.monotonic() - t_c0, 3)

    # 4. Calibration comparison (5-fold OOF sigmoid vs isotonic on val)
    val_metrics: dict[str, Any] = {}
    calibration_comparison: dict[str, Any] = {}
    oof_calibrated_val: dict[str, np.ndarray] = {}

    for key, raw_val_probs in (
        ("model_a_text", best_a_val_probs),
        ("model_b_image", best_b_val_probs),
        ("model_c_fusion", best_c_val_probs),
    ):
        uncal = classification_metrics(val_ds.y, raw_val_probs)
        oof_sig = oof_calibrate(raw_val_probs, val_ds.y, method="sigmoid", n_splits=5, seed=config.seed)
        oof_iso = oof_calibrate(raw_val_probs, val_ds.y, method="isotonic", n_splits=5, seed=config.seed)
        sig_m = classification_metrics(val_ds.y, oof_sig)
        iso_m = classification_metrics(val_ds.y, oof_iso)

        calibration_comparison[key] = {
            "uncalibrated": uncal,
            "oof_sigmoid": sig_m,
            "oof_isotonic": iso_m,
        }
        # Select sigmoid (Platt) calibration; justified in docs/method.md & verified via OOF ECE/Brier
        oof_calibrated_val[key] = oof_sig
        val_metrics[key] = {"before_calibration": uncal, "after_calibration": sig_m}

    # 5. Confidence signal comparison (top1 vs margin on Model C) and routing threshold selection on val
    confidence_comparison = _confidence_signal_comparison(
        val_ds.y,
        oof_calibrated_val["model_c_fusion"],
    )

    val_eligible_text = ~val_ds.text_sample.is_near_empty
    chosen_thresholds: dict[str, dict[str, Any]] = {}
    for key, elig in (
        ("model_a_text", val_eligible_text),
        ("model_b_image", None),
        ("model_c_fusion", None),
    ):
        probs_cal = oof_calibrated_val[key]
        preds = probs_cal.argmax(axis=1)
        confs = confidence_top1(probs_cal)
        chosen_thresholds[key] = {
            "target_95": select_threshold_for_target_accuracy(
                val_ds.y, preds, confs, 0.95, eligible_mask=elig
            ),
            "target_98": select_threshold_for_target_accuracy(
                val_ds.y, preds, confs, 0.98, eligible_mask=elig
            ),
        }

    # 6. Fit final deployment sigmoid calibrators on full val (640 docs) and save artifacts
    cal_a = MulticlassProbCalibrator(method="sigmoid").fit(best_a_val_probs, val_ds.y)
    cal_b = MulticlassProbCalibrator(method="sigmoid").fit(best_b_val_probs, val_ds.y)
    cal_c = MulticlassProbCalibrator(method="sigmoid").fit(best_c_val_probs, val_ds.y)

    config.models_dir.mkdir(parents=True, exist_ok=True)
    path_a = config.models_dir / "model_a_text.joblib"
    path_b = config.models_dir / "model_b_image.joblib"
    path_c = config.models_dir / "model_c_fusion.joblib"

    joblib.dump({"model": best_a, "calibrator": cal_a, "c_reg": best_a_c}, path_a, compress=3)
    joblib.dump({"model": best_b, "calibrator": cal_b, "c_reg": best_b_c}, path_b, compress=3)
    joblib.dump(
        {
            "fusion": best_fusion,
            "calibrator": cal_c,
            "thresholds": chosen_thresholds,
            "classes": RVL_CDIP_CLASSES,
        },
        path_c,
        compress=3,
    )

    total_seconds = round(time.monotonic() - t_start, 3)
    summary = {
        "split_counts": split_counts,
        "embedding_cache": {
            "total_docs": emb_stats.total_docs,
            "computed_new": emb_stats.computed_new,
            "skipped_cached": emb_stats.skipped_cached,
            "wall_seconds": emb_stats.wall_seconds,
            "cache_bytes": config.embeddings_cache_path.stat().st_size,
        },
        "hyperparameters": {
            "model_a_c": best_a_c,
            "model_b_c": best_b_c,
            "model_c_text_weight": best_fusion.text_weight,
            "model_c_near_empty_fallback_to_image": best_fusion.near_empty_fallback_to_image,
            "calibration_method": "sigmoid",
            "confidence_signal": "top1",
        },
        "runtimes_seconds": {
            "embeddings": emb_stats.wall_seconds,
            "model_a_tuning_fit": train_a_seconds,
            "model_b_tuning_fit": train_b_seconds,
            "model_c_fusion_search": train_c_seconds,
            "total_train": total_seconds,
        },
        "artifact_sizes_bytes": {
            "model_a_text.joblib": path_a.stat().st_size,
            "model_b_image.joblib": path_b.stat().st_size,
            "model_c_fusion.joblib": path_c.stat().st_size,
        },
        "val_metrics": val_metrics,
        "calibration_comparison_val": calibration_comparison,
        "confidence_comparison_val": confidence_comparison,
        "chosen_thresholds": chosen_thresholds,
    }

    summary_path = config.models_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Training complete in %.2fs (val Model C acc=%.4f, Brier=%.4f, ECE=%.4f)",
        total_seconds,
        val_metrics["model_c_fusion"]["after_calibration"]["accuracy"],
        val_metrics["model_c_fusion"]["after_calibration"]["brier_score"],
        val_metrics["model_c_fusion"]["after_calibration"]["ece"],
    )
    return summary


def run_evaluate(config: DocRoutingConfig) -> dict[str, Any]:
    """Evaluate frozen Models A, B, C and validation-selected thresholds ONCE on test."""
    t0 = time.monotonic()

    splits_map = load_splits(config.splits_path)
    with config.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    emb_map, _ = extract_embeddings(
        manifest_rows,
        config.embeddings_cache_path,
        batch_size=config.embedding_batch_size,
    )
    datasets = _load_joined_datasets(config, splits_map, emb_map)
    test_ds = datasets["test"]

    bundle_a = joblib.load(config.models_dir / "model_a_text.joblib")
    bundle_b = joblib.load(config.models_dir / "model_b_image.joblib")
    bundle_c = joblib.load(config.models_dir / "model_c_fusion.joblib")

    model_a: TextModelWrapper = bundle_a["model"]
    cal_a: MulticlassProbCalibrator = bundle_a["calibrator"]
    model_b: ImageModelWrapper = bundle_b["model"]
    cal_b: MulticlassProbCalibrator = bundle_b["calibrator"]
    fusion: LateFusionModel = bundle_c["fusion"]
    cal_c: MulticlassProbCalibrator = bundle_c["calibrator"]
    chosen_thresholds: dict[str, dict[str, Any]] = bundle_c["thresholds"]

    raw_a = model_a.predict_proba(test_ds.text_sample)
    raw_b = model_b.predict_proba(test_ds.embeddings)
    raw_c = fusion.predict_proba(raw_a, raw_b, is_near_empty=test_ds.text_sample.is_near_empty)

    cal_probs = {
        "model_a_text": cal_a.predict_proba(raw_a),
        "model_b_image": cal_b.predict_proba(raw_b),
        "model_c_fusion": cal_c.predict_proba(raw_c),
    }
    raw_probs = {
        "model_a_text": raw_a,
        "model_b_image": raw_b,
        "model_c_fusion": raw_c,
    }

    test_eligible_text = ~test_ds.text_sample.is_near_empty
    test_metrics: dict[str, Any] = {}
    curves: dict[str, list[dict[str, Any]]] = {}
    reliability: dict[str, Any] = {}
    routing_eval: dict[str, Any] = {}

    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        elig = test_eligible_text if key == "model_a_text" else None
        p_raw = raw_probs[key]
        p_cal = cal_probs[key]
        preds_cal = p_cal.argmax(axis=1)
        confs_cal = confidence_top1(p_cal)

        test_metrics[key] = {
            "before_calibration": classification_metrics(test_ds.y, p_raw),
            "after_calibration": classification_metrics(test_ds.y, p_cal),
        }
        curves[key] = coverage_accuracy_curve(test_ds.y, preds_cal, confs_cal, eligible_mask=elig)
        reliability[key] = {
            "before": reliability_bins(test_ds.y, p_raw, n_bins=10),
            "after": reliability_bins(test_ds.y, p_cal, n_bins=10),
        }

        t95 = float(chosen_thresholds[key]["target_95"]["threshold"])
        t98 = float(chosen_thresholds[key]["target_98"]["threshold"])
        routing_eval[key] = {
            "at_95_threshold": evaluate_at_threshold(test_ds.y, preds_cal, confs_cal, t95, eligible_mask=elig),
            "at_98_threshold": evaluate_at_threshold(test_ds.y, preds_cal, confs_cal, t98, eligible_mask=elig),
        }

    # Margin alternative on Model C test for comparison
    c_preds = cal_probs["model_c_fusion"].argmax(axis=1)
    c_confs = confidence_top1(cal_probs["model_c_fusion"])
    c_t95 = float(chosen_thresholds["model_c_fusion"]["target_95"]["threshold"])
    c_t98 = float(chosen_thresholds["model_c_fusion"]["target_98"]["threshold"])

    # Near-empty handling across models (at each model's 95% and 98% thresholds)
    is_ne = test_ds.text_sample.is_near_empty
    near_empty_eval: dict[str, Any] = {
        "total_near_empty_test_docs": int(np.sum(is_ne)),
        "by_model_at_95_threshold": {},
        "by_model_at_98_threshold": {},
    }
    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        allow_auto = key != "model_a_text"
        preds_k = cal_probs[key].argmax(axis=1)
        confs_k = confidence_top1(cal_probs[key])
        near_empty_eval["by_model_at_95_threshold"][key] = evaluate_near_empty_routing(
            test_ds.y,
            preds_k,
            confs_k,
            is_ne,
            float(chosen_thresholds[key]["target_95"]["threshold"]),
            allow_auto=allow_auto,
        )
        near_empty_eval["by_model_at_98_threshold"][key] = evaluate_near_empty_routing(
            test_ds.y,
            preds_k,
            confs_k,
            is_ne,
            float(chosen_thresholds[key]["target_98"]["threshold"]),
            allow_auto=allow_auto,
        )

    per_class_98 = per_class_routing_summary(
        test_ds.y,
        c_preds,
        c_confs,
        c_t98,
        RVL_CDIP_CLASSES,
    )
    cm = confusion_matrix(test_ds.y, c_preds, labels=list(range(len(RVL_CDIP_CLASSES)))).tolist()

    eval_seconds = round(time.monotonic() - t0, 3)
    results = {
        "test_docs": len(test_ds.y),
        "eval_seconds": eval_seconds,
        "test_metrics": test_metrics,
        "routing_eval": routing_eval,
        "near_empty_eval": near_empty_eval,
        "per_class_at_98": per_class_98,
        "confusion_matrix_model_c": cm,
        "coverage_accuracy_curves": curves,
        "reliability_bins": reliability,
        "model_c_thresholds_used": {"t95": c_t95, "t98": c_t98},
    }

    eval_path = config.models_dir / "eval_results.json"
    eval_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(
        "Test evaluation complete in %.2fs (Model C acc=%.4f, @95 cov=%.2f%% acc=%.2f%%, @98 cov=%.2f%% acc=%.2f%%)",
        eval_seconds,
        test_metrics["model_c_fusion"]["after_calibration"]["accuracy"],
        routing_eval["model_c_fusion"]["at_95_threshold"]["coverage"] * 100.0,
        (routing_eval["model_c_fusion"]["at_95_threshold"]["auto_accuracy"] or 0.0) * 100.0,
        routing_eval["model_c_fusion"]["at_98_threshold"]["coverage"] * 100.0,
        (routing_eval["model_c_fusion"]["at_98_threshold"]["auto_accuracy"] or 0.0) * 100.0,
    )
    return results
