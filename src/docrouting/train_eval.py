"""End-to-end training (train+val only) and single-shot test evaluation orchestration."""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass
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
    evaluate_per_slice_routing,
    per_class_per_slice_routing_summary,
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


def load_joined_datasets(
    config: DocRoutingConfig,
    splits_map: dict[str, str],
    emb_map: dict[tuple[str, str], np.ndarray],
) -> dict[str, SplitDataset]:
    """Join manifest.csv, ocr.parquet, and resnet18.parquet into train/val/test SplitDatasets."""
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


def fit_pipeline_models(
    train_ds: SplitDataset,
    val_ds: SplitDataset,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit Models A, B, C on train_ds, tune/calibrate/pick per-slice thresholds on val_ds."""
    # 1. Model A (Text + Meta)
    t_a0 = time.monotonic()
    best_a: TextModelWrapper | None = None
    best_a_c = 2.0
    best_a_val_probs: np.ndarray | None = None
    best_a_loss = float("inf")
    for c_reg in (0.5, 1.0, 2.0, 5.0):
        candidate = TextModelWrapper(c_reg=c_reg).fit(train_ds.text_sample, train_ds.y)
        val_probs = candidate.predict_proba(val_ds.text_sample)
        loss = float(classification_metrics(val_ds.y, val_probs)["log_loss"])
        if loss < best_a_loss:
            best_a_loss = loss
            best_a_c = c_reg
            best_a = candidate
            best_a_val_probs = val_probs
    assert best_a is not None and best_a_val_probs is not None
    train_a_seconds = round(time.monotonic() - t_a0, 3)

    # 2. Model B (Image ResNet-18 embeddings)
    t_b0 = time.monotonic()
    best_b: ImageModelWrapper | None = None
    best_b_c = 0.1
    best_b_val_probs: np.ndarray | None = None
    best_b_loss = float("inf")
    for c_reg in (0.01, 0.05, 0.1, 0.5, 1.0):
        candidate_b = ImageModelWrapper(c_reg=c_reg).fit(train_ds.embeddings, train_ds.y)
        val_probs_b = candidate_b.predict_proba(val_ds.embeddings)
        loss_b = float(classification_metrics(val_ds.y, val_probs_b)["log_loss"])
        if loss_b < best_b_loss:
            best_b_loss = loss_b
            best_b_c = c_reg
            best_b = candidate_b
            best_b_val_probs = val_probs_b
    assert best_b is not None and best_b_val_probs is not None
    train_b_seconds = round(time.monotonic() - t_b0, 3)

    # 3. Model C (Late Fusion): select text_weight on text-bearing val slice (near-empty uses Model B)
    t_c0 = time.monotonic()
    val_ne = val_ds.text_sample.is_near_empty
    val_tb = ~val_ne
    best_fusion: LateFusionModel | None = None
    best_c_val_probs: np.ndarray | None = None
    best_c_loss = float("inf")
    for weight in np.linspace(0.0, 1.0, 21):
        fusion = LateFusionModel(
            text_weight=round(float(weight), 2),
            near_empty_fallback_to_image=True,
        )
        val_probs_c = fusion.predict_proba(
            best_a_val_probs,
            best_b_val_probs,
            is_near_empty=val_ne,
        )
        loss_c = float(classification_metrics(val_ds.y[val_tb], val_probs_c[val_tb])["log_loss"])
        if loss_c < best_c_loss:
            best_c_loss = loss_c
            best_fusion = fusion
            best_c_val_probs = val_probs_c
    assert best_fusion is not None and best_c_val_probs is not None
    train_c_seconds = round(time.monotonic() - t_c0, 3)

    # 4. 5-fold OOF sigmoid vs isotonic calibration comparison on val
    oof_sig_a = oof_calibrate(best_a_val_probs, val_ds.y, method="sigmoid", n_splits=5, seed=seed)
    oof_iso_a = oof_calibrate(best_a_val_probs, val_ds.y, method="isotonic", n_splits=5, seed=seed)

    oof_sig_b = oof_calibrate(best_b_val_probs, val_ds.y, method="sigmoid", n_splits=5, seed=seed)
    oof_iso_b = oof_calibrate(best_b_val_probs, val_ds.y, method="isotonic", n_splits=5, seed=seed)

    # Model C's own calibrator is calibrated on text-bearing val docs; near-empty uses Model B's calibrator
    oof_sig_c_text = oof_calibrate(best_c_val_probs, val_ds.y, method="sigmoid", n_splits=5, seed=seed)
    oof_iso_c_text = oof_calibrate(best_c_val_probs, val_ds.y, method="isotonic", n_splits=5, seed=seed)

    oof_sig_c_combined = np.where(val_ne[:, None], oof_sig_b, oof_sig_c_text)
    oof_iso_c_combined = np.where(val_ne[:, None], oof_iso_b, oof_iso_c_text)

    calibration_comparison = {
        "model_a_text": {
            "uncalibrated": classification_metrics(val_ds.y, best_a_val_probs),
            "oof_sigmoid": classification_metrics(val_ds.y, oof_sig_a),
            "oof_isotonic": classification_metrics(val_ds.y, oof_iso_a),
        },
        "model_b_image": {
            "uncalibrated": classification_metrics(val_ds.y, best_b_val_probs),
            "oof_sigmoid": classification_metrics(val_ds.y, oof_sig_b),
            "oof_isotonic": classification_metrics(val_ds.y, oof_iso_b),
        },
        "model_c_fusion": {
            "uncalibrated": classification_metrics(val_ds.y, best_c_val_probs),
            "oof_sigmoid": classification_metrics(val_ds.y, oof_sig_c_combined),
            "oof_isotonic": classification_metrics(val_ds.y, oof_iso_c_combined),
        },
    }

    val_metrics = {
        key: {
            "before_calibration": calibration_comparison[key]["uncalibrated"],
            "after_calibration": calibration_comparison[key]["oof_sigmoid"],
        }
        for key in ("model_a_text", "model_b_image", "model_c_fusion")
    }

    confidence_comparison = _confidence_signal_comparison(
        val_ds.y,
        oof_sig_c_combined,
        eligible_mask=val_tb,
    )

    # 5. Threshold selection strictly on val:
    #    - Model A: eligible_mask = ~is_near_empty (never auto-routes near-empty on text)
    #    - Model B: all val docs
    #    - Model C text-bearing slice: eligible_mask = ~is_near_empty (near-empty slice delegates to Model B)
    chosen_thresholds: dict[str, dict[str, Any]] = {}
    for key, probs_cal, elig in (
        ("model_a_text", oof_sig_a, val_tb),
        ("model_b_image", oof_sig_b, None),
        ("model_c_fusion", oof_sig_c_text, val_tb),
    ):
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

    # 6. Fit deployment Platt calibrators on full val
    cal_a = MulticlassProbCalibrator(method="sigmoid").fit(best_a_val_probs, val_ds.y)
    cal_b = MulticlassProbCalibrator(method="sigmoid").fit(best_b_val_probs, val_ds.y)
    cal_c = MulticlassProbCalibrator(method="sigmoid").fit(best_c_val_probs[val_tb], val_ds.y[val_tb])

    return {
        "model_a": best_a,
        "cal_a": cal_a,
        "model_a_c": best_a_c,
        "model_b": best_b,
        "cal_b": cal_b,
        "model_b_c": best_b_c,
        "fusion": best_fusion,
        "cal_c": cal_c,
        "chosen_thresholds": chosen_thresholds,
        "val_metrics": val_metrics,
        "calibration_comparison_val": calibration_comparison,
        "confidence_comparison_val": confidence_comparison,
        "runtimes": {
            "model_a_tuning_fit": train_a_seconds,
            "model_b_tuning_fit": train_b_seconds,
            "model_c_fusion_search": train_c_seconds,
        },
    }


def evaluate_fitted_models(
    fitted: dict[str, Any],
    test_ds: SplitDataset,
    *,
    seed: int = 42,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    """Evaluate fitted models and frozen thresholds once on a test SplitDataset."""
    t0 = time.monotonic()

    model_a: TextModelWrapper = fitted["model_a"]
    cal_a: MulticlassProbCalibrator = fitted["cal_a"]
    model_b: ImageModelWrapper = fitted["model_b"]
    cal_b: MulticlassProbCalibrator = fitted["cal_b"]
    fusion: LateFusionModel = fitted["fusion"]
    cal_c: MulticlassProbCalibrator = fitted["cal_c"]
    chosen_thresholds: dict[str, dict[str, Any]] = fitted["chosen_thresholds"]

    is_ne = test_ds.text_sample.is_near_empty
    elig_text = ~is_ne

    raw_a = model_a.predict_proba(test_ds.text_sample)
    raw_b = model_b.predict_proba(test_ds.embeddings)
    raw_c = fusion.predict_proba(raw_a, raw_b, is_near_empty=is_ne)

    cal_a_probs = cal_a.predict_proba(raw_a)
    cal_b_probs = cal_b.predict_proba(raw_b)
    cal_c_text_probs = cal_c.predict_proba(raw_c)
    # Per-slice calibrated probabilities for Model C: near-empty uses Model B's own calibrator
    cal_c_effective_probs = np.where(is_ne[:, None], cal_b_probs, cal_c_text_probs)

    test_metrics = {
        "model_a_text": {
            "before_calibration": classification_metrics(
                test_ds.y, raw_a, with_ci=True, n_resamples=n_resamples, seed=seed
            ),
            "after_calibration": classification_metrics(
                test_ds.y, cal_a_probs, with_ci=True, n_resamples=n_resamples, seed=seed
            ),
        },
        "model_b_image": {
            "before_calibration": classification_metrics(
                test_ds.y, raw_b, with_ci=True, n_resamples=n_resamples, seed=seed
            ),
            "after_calibration": classification_metrics(
                test_ds.y, cal_b_probs, with_ci=True, n_resamples=n_resamples, seed=seed
            ),
        },
        "model_c_fusion": {
            "before_calibration": classification_metrics(
                test_ds.y, raw_c, with_ci=True, n_resamples=n_resamples, seed=seed
            ),
            "after_calibration": classification_metrics(
                test_ds.y,
                cal_c_effective_probs,
                with_ci=True,
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
    }

    t_a95 = float(chosen_thresholds["model_a_text"]["target_95"]["threshold"])
    t_a98 = float(chosen_thresholds["model_a_text"]["target_98"]["threshold"])
    t_b95 = float(chosen_thresholds["model_b_image"]["target_95"]["threshold"])
    t_b98 = float(chosen_thresholds["model_b_image"]["target_98"]["threshold"])
    t_c95 = float(chosen_thresholds["model_c_fusion"]["target_95"]["threshold"])
    t_c98 = float(chosen_thresholds["model_c_fusion"]["target_98"]["threshold"])

    preds_a = cal_a_probs.argmax(axis=1)
    confs_a = confidence_top1(cal_a_probs)
    preds_b = cal_b_probs.argmax(axis=1)
    confs_b = confidence_top1(cal_b_probs)
    preds_c = cal_c_effective_probs.argmax(axis=1)
    confs_c = confidence_top1(cal_c_effective_probs)

    routing_eval = {
        "model_a_text": {
            "at_95_threshold": evaluate_at_threshold(
                test_ds.y, preds_a, confs_a, t_a95, eligible_mask=elig_text, with_ci=True, seed=seed
            ),
            "at_98_threshold": evaluate_at_threshold(
                test_ds.y, preds_a, confs_a, t_a98, eligible_mask=elig_text, with_ci=True, seed=seed
            ),
        },
        "model_b_image": {
            "at_95_threshold": evaluate_at_threshold(
                test_ds.y, preds_b, confs_b, t_b95, with_ci=True, seed=seed
            ),
            "at_98_threshold": evaluate_at_threshold(
                test_ds.y, preds_b, confs_b, t_b98, with_ci=True, seed=seed
            ),
        },
        "model_c_fusion": {
            "at_95_threshold": evaluate_per_slice_routing(
                test_ds.y,
                cal_c_text_probs,
                cal_b_probs,
                is_ne,
                t_c95,
                t_b95,
                with_ci=True,
                n_resamples=n_resamples,
                seed=seed,
            ),
            "at_98_threshold": evaluate_per_slice_routing(
                test_ds.y,
                cal_c_text_probs,
                cal_b_probs,
                is_ne,
                t_c98,
                t_b98,
                with_ci=True,
                n_resamples=n_resamples,
                seed=seed,
            ),
        },
    }

    curves = {
        "model_a_text": coverage_accuracy_curve(test_ds.y, preds_a, confs_a, eligible_mask=elig_text),
        "model_b_image": coverage_accuracy_curve(test_ds.y, preds_b, confs_b),
        "model_c_fusion": coverage_accuracy_curve(test_ds.y, preds_c, confs_c),
    }

    reliability = {
        "model_a_text": {
            "before": reliability_bins(test_ds.y, raw_a, n_bins=10),
            "after": reliability_bins(test_ds.y, cal_a_probs, n_bins=10),
        },
        "model_b_image": {
            "before": reliability_bins(test_ds.y, raw_b, n_bins=10),
            "after": reliability_bins(test_ds.y, cal_b_probs, n_bins=10),
        },
        "model_c_fusion": {
            "before": reliability_bins(test_ds.y, raw_c, n_bins=10),
            "after": reliability_bins(test_ds.y, cal_c_effective_probs, n_bins=10),
        },
    }

    near_empty_eval = {
        "total_near_empty_test_docs": int(np.sum(is_ne)),
        "by_model_at_95_threshold": {
            "model_a_text": evaluate_near_empty_routing(
                test_ds.y, preds_a, confs_a, is_ne, t_a95, allow_auto=False, with_ci=True, seed=seed
            ),
            "model_b_image": evaluate_near_empty_routing(
                test_ds.y, preds_b, confs_b, is_ne, t_b95, allow_auto=True, with_ci=True, seed=seed
            ),
            "model_c_fusion": routing_eval["model_c_fusion"]["at_95_threshold"]["near_empty_slice"],
        },
        "by_model_at_98_threshold": {
            "model_a_text": evaluate_near_empty_routing(
                test_ds.y, preds_a, confs_a, is_ne, t_a98, allow_auto=False, with_ci=True, seed=seed
            ),
            "model_b_image": evaluate_near_empty_routing(
                test_ds.y, preds_b, confs_b, is_ne, t_b98, allow_auto=True, with_ci=True, seed=seed
            ),
            "model_c_fusion": routing_eval["model_c_fusion"]["at_98_threshold"]["near_empty_slice"],
        },
    }

    per_class_98 = per_class_per_slice_routing_summary(
        test_ds.y,
        cal_c_text_probs,
        cal_b_probs,
        is_ne,
        t_c98,
        t_b98,
        RVL_CDIP_CLASSES,
    )
    cm = confusion_matrix(test_ds.y, preds_c, labels=list(range(len(RVL_CDIP_CLASSES)))).tolist()

    return {
        "test_docs": int(len(test_ds.y)),
        "eval_seconds": round(time.monotonic() - t0, 3),
        "test_metrics": test_metrics,
        "routing_eval": routing_eval,
        "near_empty_eval": near_empty_eval,
        "per_class_at_98": per_class_98,
        "confusion_matrix_model_c": cm,
        "coverage_accuracy_curves": curves,
        "reliability_bins": reliability,
        "model_c_thresholds_used": {
            "text_slice_t95": t_c95,
            "near_empty_slice_t95": t_b95,
            "text_slice_t98": t_c98,
            "near_empty_slice_t98": t_b98,
        },
    }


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
    datasets = load_joined_datasets(config, splits_map, emb_map)
    fitted = fit_pipeline_models(datasets["train"], datasets["val"], seed=config.seed)

    config.models_dir.mkdir(parents=True, exist_ok=True)
    path_a = config.models_dir / "model_a_text.joblib"
    path_b = config.models_dir / "model_b_image.joblib"
    path_c = config.models_dir / "model_c_fusion.joblib"

    joblib.dump(
        {"model": fitted["model_a"], "calibrator": fitted["cal_a"], "c_reg": fitted["model_a_c"]},
        path_a,
        compress=3,
    )
    joblib.dump(
        {"model": fitted["model_b"], "calibrator": fitted["cal_b"], "c_reg": fitted["model_b_c"]},
        path_b,
        compress=3,
    )
    joblib.dump(
        {
            "fusion": fitted["fusion"],
            "calibrator": fitted["cal_c"],
            "thresholds": fitted["chosen_thresholds"],
            "classes": RVL_CDIP_CLASSES,
        },
        path_c,
        compress=3,
    )

    total_seconds = round(time.monotonic() - t_start, 3)
    rt = fitted["runtimes"]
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
            "model_a_c": fitted["model_a_c"],
            "model_b_c": fitted["model_b_c"],
            "model_c_text_weight": fitted["fusion"].text_weight,
            "model_c_near_empty_policy": "model_b_calibrator_and_threshold",
            "calibration_method": "sigmoid",
            "confidence_signal": "top1",
        },
        "runtimes_seconds": {
            "embeddings": emb_stats.wall_seconds,
            "model_a_tuning_fit": rt["model_a_tuning_fit"],
            "model_b_tuning_fit": rt["model_b_tuning_fit"],
            "model_c_fusion_search": rt["model_c_fusion_search"],
            "total_train": total_seconds,
        },
        "artifact_sizes_bytes": {
            "model_a_text.joblib": path_a.stat().st_size,
            "model_b_image.joblib": path_b.stat().st_size,
            "model_c_fusion.joblib": path_c.stat().st_size,
        },
        "val_metrics": fitted["val_metrics"],
        "calibration_comparison_val": fitted["calibration_comparison_val"],
        "confidence_comparison_val": fitted["confidence_comparison_val"],
        "chosen_thresholds": fitted["chosen_thresholds"],
    }

    summary_path = config.models_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Training complete in %.2fs (val Model C acc=%.4f, Brier=%.4f, ECE=%.4f)",
        total_seconds,
        summary["val_metrics"]["model_c_fusion"]["after_calibration"]["accuracy"],
        summary["val_metrics"]["model_c_fusion"]["after_calibration"]["brier_score"],
        summary["val_metrics"]["model_c_fusion"]["after_calibration"]["ece"],
    )
    return summary


def run_evaluate(config: DocRoutingConfig) -> dict[str, Any]:
    """Evaluate frozen Models A, B, C and validation-selected thresholds ONCE on test."""
    splits_map = load_splits(config.splits_path)
    with config.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    emb_map, _ = extract_embeddings(
        manifest_rows,
        config.embeddings_cache_path,
        batch_size=config.embedding_batch_size,
    )
    datasets = load_joined_datasets(config, splits_map, emb_map)
    test_ds = datasets["test"]

    bundle_a = joblib.load(config.models_dir / "model_a_text.joblib")
    bundle_b = joblib.load(config.models_dir / "model_b_image.joblib")
    bundle_c = joblib.load(config.models_dir / "model_c_fusion.joblib")

    fitted = {
        "model_a": bundle_a["model"],
        "cal_a": bundle_a["calibrator"],
        "model_b": bundle_b["model"],
        "cal_b": bundle_b["calibrator"],
        "fusion": bundle_c["fusion"],
        "cal_c": bundle_c["calibrator"],
        "chosen_thresholds": bundle_c["thresholds"],
    }

    results = evaluate_fitted_models(fitted, test_ds, seed=config.seed, n_resamples=1000)
    eval_path = config.models_dir / "eval_results.json"
    eval_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(
        "Test evaluation complete in %.2fs (Model C acc=%.4f, @95 cov=%.2f%% acc=%.2f%%, @98 cov=%.2f%% acc=%.2f%%)",
        results["eval_seconds"],
        results["test_metrics"]["model_c_fusion"]["after_calibration"]["accuracy"],
        results["routing_eval"]["model_c_fusion"]["at_95_threshold"]["coverage"] * 100.0,
        (results["routing_eval"]["model_c_fusion"]["at_95_threshold"]["auto_accuracy"] or 0.0) * 100.0,
        results["routing_eval"]["model_c_fusion"]["at_98_threshold"]["coverage"] * 100.0,
        (results["routing_eval"]["model_c_fusion"]["at_98_threshold"]["auto_accuracy"] or 0.0) * 100.0,
    )
    return results
