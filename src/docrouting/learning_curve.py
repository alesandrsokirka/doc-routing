"""Learning curve experiment across 40, 80, and 160 labeled docs/class."""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from collections import defaultdict
from typing import Any

import numpy as np

from docrouting.config import DocRoutingConfig
from docrouting.embeddings import extract_embeddings
from docrouting.fetch import RVL_CDIP_CLASSES
from docrouting.models import TextSample
from docrouting.splits import load_splits
from docrouting.train_eval import (
    SplitDataset,
    evaluate_fitted_models,
    fit_pipeline_models,
    load_joined_datasets,
)

logger = logging.getLogger(__name__)


def subsample_train_dataset(
    train_ds: SplitDataset,
    per_class: int,
    seed: int,
    *,
    num_classes: int = len(RVL_CDIP_CLASSES),
) -> SplitDataset:
    """Deterministically sample exactly `per_class` rows per class from train_ds."""
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label_idx in enumerate(train_ds.y.tolist()):
        by_class[int(label_idx)].append(idx)

    rng = random.Random(seed)
    chosen_indices: list[int] = []
    for class_idx in range(num_classes):
        candidates = by_class.get(class_idx, [])
        if len(candidates) < per_class:
            raise ValueError(
                f"Class {class_idx} has only {len(candidates)} train examples (< {per_class})."
            )
        if len(candidates) == per_class:
            chosen_indices.extend(candidates)
        else:
            chosen_indices.extend(rng.sample(candidates, per_class))

    chosen_indices.sort()
    idx_arr = np.asarray(chosen_indices, dtype=np.int64)
    return SplitDataset(
        doc_ids=[train_ds.doc_ids[i] for i in chosen_indices],
        y=train_ds.y[idx_arr],
        text_sample=TextSample(
            texts=[train_ds.text_sample.texts[i] for i in chosen_indices],
            char_counts=train_ds.text_sample.char_counts[idx_arr],
            ocr_confidences=train_ds.text_sample.ocr_confidences[idx_arr],
            is_near_empty=train_ds.text_sample.is_near_empty[idx_arr],
        ),
        embeddings=train_ds.embeddings[idx_arr],
    )


def _aggregate_metric(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_learning_curve(
    config: DocRoutingConfig,
    *,
    sizes: tuple[int, ...] = (40, 80, 160),
    seeds_small: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Retrain A/B/C at 40, 80, and 160 docs/class on fixed val/test splits."""
    t0 = time.monotonic()

    splits_map = load_splits(config.splits_path)
    with config.manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    emb_map, _ = extract_embeddings(
        manifest_rows,
        config.embeddings_cache_path,
        batch_size=config.embedding_batch_size,
    )
    datasets = load_joined_datasets(config, splits_map, emb_map)
    full_train = datasets["train"]
    val_ds = datasets["val"]
    test_ds = datasets["test"]

    points: list[dict[str, Any]] = []
    for per_class in sizes:
        seeds = (config.seed,) if per_class >= 160 else seeds_small
        runs: list[dict[str, Any]] = []

        for seed in seeds:
            sub_train = subsample_train_dataset(full_train, per_class=per_class, seed=seed)
            fitted = fit_pipeline_models(sub_train, val_ds, seed=seed)
            ev = evaluate_fitted_models(fitted, test_ds, seed=config.seed, n_resamples=1000)

            mc = ev["test_metrics"]["model_c_fusion"]["after_calibration"]
            ma = ev["test_metrics"]["model_a_text"]["after_calibration"]
            mb = ev["test_metrics"]["model_b_image"]["after_calibration"]
            r95 = ev["routing_eval"]["model_c_fusion"]["at_95_threshold"]
            r98 = ev["routing_eval"]["model_c_fusion"]["at_98_threshold"]

            runs.append(
                {
                    "seed": int(seed),
                    "train_docs": int(len(sub_train.y)),
                    "model_a_accuracy": float(ma["accuracy"]),
                    "model_b_accuracy": float(mb["accuracy"]),
                    "model_c_accuracy": float(mc["accuracy"]),
                    "model_c_accuracy_ci_95": mc["accuracy_ci_95"],
                    "model_c_macro_f1": float(mc["macro_f1"]),
                    "model_c_macro_f1_ci_95": mc["macro_f1_ci_95"],
                    "cov_95": float(r95["coverage"]),
                    "cov_95_ci_95": r95["coverage_ci_95"],
                    "acc_95": float(r95["auto_accuracy"]) if r95["auto_accuracy"] is not None else None,
                    "acc_95_ci_95": r95["auto_accuracy_ci_95"],
                    "cov_98": float(r98["coverage"]),
                    "cov_98_ci_95": r98["coverage_ci_95"],
                    "acc_98": float(r98["auto_accuracy"]) if r98["auto_accuracy"] is not None else None,
                    "acc_98_ci_95": r98["auto_accuracy_ci_95"],
                }
            )
            logger.info(
                "Learning curve n=%d/class (seed=%d): C acc=%.2f%%, @95 cov=%.2f%% (acc=%.2f%%), @98 cov=%.2f%% (acc=%.2f%%)",
                per_class,
                seed,
                mc["accuracy"] * 100.0,
                r95["coverage"] * 100.0,
                (r95["auto_accuracy"] or 0.0) * 100.0,
                r98["coverage"] * 100.0,
                (r98["auto_accuracy"] or 0.0) * 100.0,
            )

        point_summary: dict[str, Any] = {
            "docs_per_class": int(per_class),
            "total_train_docs": int(per_class * len(RVL_CDIP_CLASSES)),
            "num_seeds": len(seeds),
            "runs": runs,
            "aggregate": {
                "model_c_accuracy": _aggregate_metric([r["model_c_accuracy"] for r in runs]),
                "model_c_macro_f1": _aggregate_metric([r["model_c_macro_f1"] for r in runs]),
                "cov_95": _aggregate_metric([r["cov_95"] for r in runs]),
                "acc_95": _aggregate_metric([r["acc_95"] for r in runs if r["acc_95"] is not None]),
                "cov_98": _aggregate_metric([r["cov_98"] for r in runs]),
                "acc_98": _aggregate_metric([r["acc_98"] for r in runs if r["acc_98"] is not None]),
            },
        }
        points.append(point_summary)

    payload = {
        "val_docs": int(len(val_ds.y)),
        "test_docs": int(len(test_ds.y)),
        "runtime_seconds": round(time.monotonic() - t0, 3),
        "points": points,
    }

    out_path = config.models_dir / "learning_curve.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Learning curve complete in %.2fs -> %s", payload["runtime_seconds"], out_path)
    return payload
