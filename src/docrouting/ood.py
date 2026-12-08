"""Out-of-distribution (RVL-CDIP-N) fetch and frozen-model evaluation."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

from docrouting.config import DocRoutingConfig
from docrouting.embeddings import extract_embeddings
from docrouting.fetch import MANIFEST_COLUMNS, RVL_CDIP_CLASSES
from docrouting.metrics import wilson_interval
from docrouting.models import TextSample
from docrouting.ocr import run_ocr
from docrouting.routing import confidence_top1, per_class_per_slice_routing_summary
from docrouting.train_eval import CLASS_TO_IDX, SplitDataset, evaluate_fitted_models

logger = logging.getLogger(__name__)

RVL_CDIP_N_REPO = "jordyvl/RVL-CDIP-N"
RVL_CDIP_N_SHARDS: tuple[str, ...] = (
    "data/test-00000-of-00005-cef488e4b4dd5501.parquet",
    "data/test-00001-of-00005-a29fe609092d15f7.parquet",
    "data/test-00002-of-00005-a40cf935141ff044.parquet",
    "data/test-00003-of-00005-dfc3810e5fb885f0.parquet",
    "data/test-00004-of-00005-45917f075debcae2.parquet",
)
RVL_CDIP_N_CLASSES: tuple[str, ...] = (
    "budget",
    "email",
    "form",
    "handwritten",
    "invoice",
    "letter",
    "memo",
    "news_article",
    "questionnaire",
    "resume",
    "scientific_publication",
    "specification",
)
ABSENT_FROM_RVL_CDIP_N: tuple[str, ...] = tuple(
    cls for cls in RVL_CDIP_CLASSES if cls not in RVL_CDIP_N_CLASSES
)


def map_ood_label_to_id_index(
    ood_label_idx: int,
    id_classes: tuple[str, ...] = RVL_CDIP_CLASSES,
) -> tuple[str, int]:
    """Map an integer RVL-CDIP-N label to its class name and 16-class model index."""
    idx = int(ood_label_idx)
    if idx < 0 or idx >= len(RVL_CDIP_N_CLASSES):
        raise ValueError(f"RVL-CDIP-N label index out of range: {idx}")
    label_name = RVL_CDIP_N_CLASSES[idx]
    return label_name, id_classes.index(label_name)


def _extract_image_bytes(cell: Any) -> bytes:
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw)
    if isinstance(cell, (bytes, bytearray, memoryview)):
        return bytes(cell)
    raise TypeError(f"Unsupported Parquet image cell payload: {type(cell).__name__}")


def _download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    total_bytes = 0
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    total_bytes += len(chunk)
    os.replace(tmp_path, dest)
    return total_bytes


def fetch_rvl_cdip_n(ood_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Download RVL-CDIP-N Parquet shards locally and materialize JPEG images + manifest.csv."""
    manifest_path = ood_dir / "manifest.csv"
    shards_dir = ood_dir / "shards"
    images_dir = ood_dir / "images"

    if manifest_path.exists() and not force:
        with manifest_path.open("r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        counts = dict(sorted(Counter(r["label"] for r in rows).items()))
        logger.info("Using cached RVL-CDIP-N manifest (%d docs) at %s", len(rows), manifest_path)
        return {
            "total_docs": len(rows),
            "manifest_path": str(manifest_path),
            "class_counts": counts,
            "downloaded_shards": 0,
        }

    t0 = time.monotonic()
    shard_bytes_total = 0
    downloaded_shards = 0
    manifest_rows: list[dict[str, str]] = []
    global_idx = 0

    for shard_rel in RVL_CDIP_N_SHARDS:
        shard_path = shards_dir / Path(shard_rel).name
        if not shard_path.exists() or force:
            url = f"https://huggingface.co/datasets/{RVL_CDIP_N_REPO}/resolve/main/{shard_rel}"
            logger.info("Downloading %s -> %s", url, shard_path)
            shard_bytes_total += _download_file(url, shard_path)
            downloaded_shards += 1
        else:
            shard_bytes_total += shard_path.stat().st_size

        table = pq.read_table(shard_path, columns=["image", "label"])
        images_col = table["image"].to_pylist()
        labels_col = table["label"].to_pylist()

        for raw_cell, ood_label_idx in zip(images_col, labels_col, strict=True):
            label_name, _ = map_ood_label_to_id_index(int(ood_label_idx))
            raw_bytes = _extract_image_bytes(raw_cell)

            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                doc_id = f"ood_{label_name}_{global_idx:05d}"
                out_path = images_dir / label_name / f"{doc_id}.jpg"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_img = out_path.with_suffix(".jpg.tmp")
                if img.format == "JPEG" and img.mode in ("L", "RGB"):
                    tmp_img.write_bytes(raw_bytes)
                    os.replace(tmp_img, out_path)
                    disk_bytes = raw_bytes
                else:
                    rgb = img.convert("RGB")
                    rgb.save(tmp_img, format="JPEG", quality=95)
                    os.replace(tmp_img, out_path)
                    disk_bytes = out_path.read_bytes()

            sha256 = hashlib.sha256(disk_bytes).hexdigest()
            manifest_rows.append(
                {
                    "doc_id": doc_id,
                    "split": "ood",
                    "label": label_name,
                    "source_index": str(global_idx),
                    "image_path": out_path.as_posix(),
                    "width": str(width),
                    "height": str(height),
                    "sha256": sha256,
                }
            )
            global_idx += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_path.with_suffix(".csv.tmp")
    with tmp_manifest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(manifest_rows)
    os.replace(tmp_manifest, manifest_path)

    counts = dict(sorted(Counter(r["label"] for r in manifest_rows).items()))
    wall = round(time.monotonic() - t0, 2)
    logger.info(
        "Materialized %d RVL-CDIP-N docs across %d classes in %.2fs",
        len(manifest_rows),
        len(counts),
        wall,
    )
    return {
        "total_docs": len(manifest_rows),
        "manifest_path": str(manifest_path),
        "class_counts": counts,
        "shard_bytes": shard_bytes_total,
        "downloaded_shards": downloaded_shards,
        "wall_seconds": wall,
    }


def _load_ood_dataset(config: DocRoutingConfig, manifest_rows: list[dict[str, str]], emb_map: dict[tuple[str, str], np.ndarray]) -> SplitDataset:
    ocr_table = pq.read_table(config.ocr_cache_path)
    ocr_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["doc_id"]), str(r["sha256"])): r for r in ocr_table.to_pylist()
    }

    doc_ids: list[str] = []
    ys: list[int] = []
    texts: list[str] = []
    char_counts: list[float] = []
    ocr_confs: list[float] = []
    near_empties: list[bool] = []
    embeddings: list[np.ndarray] = []

    for m_row in manifest_rows:
        key = (m_row["doc_id"], m_row["sha256"])
        ocr_row = ocr_by_key.get(key)
        emb = emb_map.get(key)
        if ocr_row is None or emb is None:
            raise RuntimeError(f"Missing OOD OCR or embedding entry for {key}")
        doc_ids.append(m_row["doc_id"])
        ys.append(CLASS_TO_IDX[m_row["label"]])
        texts.append(str(ocr_row["text"]))
        char_counts.append(float(ocr_row["char_count"]))
        ocr_confs.append(
            float(ocr_row["ocr_mean_confidence"])
            if ocr_row["ocr_mean_confidence"] is not None
            else float("nan")
        )
        near_empties.append(bool(ocr_row["is_near_empty"]))
        embeddings.append(emb)

    return SplitDataset(
        doc_ids=doc_ids,
        y=np.array(ys, dtype=np.int64),
        text_sample=TextSample(
            texts=texts,
            char_counts=np.array(char_counts, dtype=np.float64),
            ocr_confidences=np.array(ocr_confs, dtype=np.float64),
            is_near_empty=np.array(near_empties, dtype=bool),
        ),
        embeddings=np.vstack(embeddings).astype(np.float32),
    )


def analyze_silent_failures(
    y_true: np.ndarray,
    effective_probs: np.ndarray,
    is_near_empty: np.ndarray,
    threshold_text: float,
    threshold_ne: float,
    class_names: tuple[str, ...] = RVL_CDIP_CLASSES,
    present_classes: tuple[str, ...] = RVL_CDIP_N_CLASSES,
) -> dict[str, Any]:
    """Summarize high-confidence wrong predictions (silent routing failures) under OOD shift."""
    y_true = np.asarray(y_true, dtype=np.int64)
    effective_probs = np.asarray(effective_probs, dtype=np.float64)
    ne_mask = np.asarray(is_near_empty, dtype=bool)

    preds = effective_probs.argmax(axis=1)
    confs = confidence_top1(effective_probs)
    thresholds = np.where(ne_mask, float(threshold_ne), float(threshold_text))
    auto_mask = confs >= thresholds
    silent_err_mask = auto_mask & (preds != y_true)

    auto_count = int(np.sum(auto_mask))
    err_count = int(np.sum(silent_err_mask))
    absent_indices = {class_names.index(name) for name in ABSENT_FROM_RVL_CDIP_N if name in class_names}

    by_true_class: list[dict[str, Any]] = []
    for name in present_classes:
        idx = class_names.index(name)
        cls_mask = y_true == idx
        total = int(np.sum(cls_mask))
        cls_auto = cls_mask & auto_mask
        cls_auto_cnt = int(np.sum(cls_auto))
        cls_err = cls_mask & silent_err_mask
        cls_err_cnt = int(np.sum(cls_err))
        cls_correct_cnt = cls_auto_cnt - cls_err_cnt
        acc = float(cls_correct_cnt / cls_auto_cnt) if cls_auto_cnt > 0 else None
        acc_lo, acc_hi = wilson_interval(cls_correct_cnt, cls_auto_cnt)
        mean_err_conf = float(np.mean(confs[cls_err])) if cls_err_cnt > 0 else None
        by_true_class.append(
            {
                "label": name,
                "total": total,
                "auto_count": cls_auto_cnt,
                "auto_errors": cls_err_cnt,
                "auto_accuracy": acc,
                "auto_accuracy_ci_95": [acc_lo, acc_hi] if acc_lo is not None else [None, None],
                "silent_failure_share_of_class": float(cls_err_cnt / total) if total > 0 else 0.0,
                "mean_err_conf": mean_err_conf,
            }
        )
    by_true_class.sort(key=lambda r: (-r["auto_errors"], r["label"]))

    pred_counts: Counter[str] = Counter()
    pair_confs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for i in np.where(silent_err_mask)[0]:
        t_lbl = class_names[int(y_true[i])]
        p_lbl = class_names[int(preds[i])]
        pred_counts[p_lbl] += 1
        pair_confs[(t_lbl, p_lbl)].append(float(confs[i]))

    top_confusion_pairs = [
        {
            "true_label": t_lbl,
            "predicted_label": p_lbl,
            "count": len(vals),
            "mean_conf": round(float(np.mean(vals)), 4),
        }
        for (t_lbl, p_lbl), vals in sorted(
            pair_confs.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )[:10]
    ]

    return {
        "auto_count": auto_count,
        "silent_failure_count": err_count,
        "silent_failure_rate": float(err_count / auto_count) if auto_count > 0 else None,
        "mean_error_confidence": float(np.mean(confs[silent_err_mask])) if err_count > 0 else None,
        "absent_class_predictions_total": int(sum(1 for p in preds if int(p) in absent_indices)),
        "absent_class_predictions_auto": int(sum(1 for p in preds[auto_mask] if int(p) in absent_indices)),
        "by_true_class": by_true_class,
        "by_predicted_class": dict(sorted(pred_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "top_confusion_pairs": top_confusion_pairs,
    }


def _filtered_per_class_summary(
    y_true: np.ndarray,
    cal_c_text_probs: np.ndarray,
    cal_b_probs: np.ndarray,
    is_ne: np.ndarray,
    threshold_text: float,
    threshold_ne: float,
    overall_acc_by_label: dict[str, float],
    silent_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    raw_rows = per_class_per_slice_routing_summary(
        y_true,
        cal_c_text_probs,
        cal_b_probs,
        is_ne,
        threshold_text,
        threshold_ne,
        RVL_CDIP_CLASSES,
    )
    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        lbl = row["label"]
        if lbl not in RVL_CDIP_N_CLASSES:
            continue
        sf = silent_by_label[lbl]
        filtered.append(
            {
                **row,
                "overall_accuracy": overall_acc_by_label[lbl],
                "auto_errors": int(sf["auto_errors"]),
                "mean_err_conf": sf["mean_err_conf"],
            }
        )
    return filtered


def run_ood_evaluation(config: DocRoutingConfig, *, fetch_if_missing: bool = True) -> dict[str, Any]:
    """Evaluate frozen Models A, B, C and validation thresholds on RVL-CDIP-N (no retraining)."""
    ood_dir = config.data_dir / "ood" / "rvl_cdip_n"
    manifest_path = ood_dir / "manifest.csv"
    ocr_cache_path = ood_dir / "ocr.parquet"
    emb_cache_path = ood_dir / "resnet18.parquet"

    if fetch_if_missing or not manifest_path.exists():
        fetch_info = fetch_rvl_cdip_n(ood_dir)
    else:
        with manifest_path.open("r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        fetch_info = {
            "total_docs": len(rows),
            "class_counts": dict(sorted(Counter(r["label"] for r in rows).items())),
        }

    ood_config = config.model_copy(
        update={
            "manifest_path": manifest_path,
            "ocr_cache_path": ocr_cache_path,
            "embeddings_cache_path": emb_cache_path,
        }
    )
    ocr_res = run_ocr(ood_config)

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))
    emb_map, emb_res = extract_embeddings(
        manifest_rows,
        emb_cache_path,
        batch_size=config.embedding_batch_size,
    )
    ood_ds = _load_ood_dataset(ood_config, manifest_rows, emb_map)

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

    eval_out = evaluate_fitted_models(fitted, ood_ds, seed=config.seed, n_resamples=1000)

    # Compute effective calibrated probs explicitly to build per-class OOD breakdowns & silent-failure analysis.
    is_ne = ood_ds.text_sample.is_near_empty
    raw_a = fitted["model_a"].predict_proba(ood_ds.text_sample)
    raw_b = fitted["model_b"].predict_proba(ood_ds.embeddings)
    raw_c = fitted["fusion"].predict_proba(raw_a, raw_b, is_near_empty=is_ne)
    cal_b_probs = fitted["cal_b"].predict_proba(raw_b)
    cal_c_text_probs = fitted["cal_c"].predict_proba(raw_c)
    cal_c_effective = np.where(is_ne[:, None], cal_b_probs, cal_c_text_probs)

    preds_c = cal_c_effective.argmax(axis=1)
    overall_acc_by_label = {
        lbl: float(np.mean(preds_c[ood_ds.y == CLASS_TO_IDX[lbl]] == CLASS_TO_IDX[lbl]))
        for lbl in RVL_CDIP_N_CLASSES
    }

    t_c95 = float(eval_out["model_c_thresholds_used"]["text_slice_t95"])
    t_b95 = float(eval_out["model_c_thresholds_used"]["near_empty_slice_t95"])
    t_c98 = float(eval_out["model_c_thresholds_used"]["text_slice_t98"])
    t_b98 = float(eval_out["model_c_thresholds_used"]["near_empty_slice_t98"])

    sf_95 = analyze_silent_failures(
        ood_ds.y, cal_c_effective, is_ne, t_c95, t_b95, RVL_CDIP_CLASSES, RVL_CDIP_N_CLASSES
    )
    sf_98 = analyze_silent_failures(
        ood_ds.y, cal_c_effective, is_ne, t_c98, t_b98, RVL_CDIP_CLASSES, RVL_CDIP_N_CLASSES
    )

    sf_95_map = {r["label"]: r for r in sf_95["by_true_class"]}
    sf_98_map = {r["label"]: r for r in sf_98["by_true_class"]}

    per_class_95 = _filtered_per_class_summary(
        ood_ds.y, cal_c_text_probs, cal_b_probs, is_ne, t_c95, t_b95, overall_acc_by_label, sf_95_map
    )
    per_class_98 = _filtered_per_class_summary(
        ood_ds.y, cal_c_text_probs, cal_b_probs, is_ne, t_c98, t_b98, overall_acc_by_label, sf_98_map
    )

    near_empty_count = int(np.sum(is_ne))
    total_docs = int(len(ood_ds.y))
    result: dict[str, Any] = {
        "dataset": {
            "name": "RVL-CDIP-N",
            "source_repo": RVL_CDIP_N_REPO,
            "paper": "Larson et al. (NeurIPS 2022)",
            "license": "cc-by-3.0",
            "total_docs": total_docs,
            "present_classes": list(RVL_CDIP_N_CLASSES),
            "absent_classes": list(ABSENT_FROM_RVL_CDIP_N),
            "class_counts": fetch_info["class_counts"],
        },
        "extraction": {
            "ocr_processed_new": ocr_res.processed_new,
            "ocr_skipped_cached": ocr_res.skipped_cached,
            "ocr_wall_seconds": ocr_res.wall_seconds,
            "embeddings_computed_new": emb_res.computed_new,
            "embeddings_skipped_cached": emb_res.skipped_cached,
            "embeddings_wall_seconds": emb_res.wall_seconds,
            "near_empty_count": near_empty_count,
            "near_empty_share": float(near_empty_count / total_docs) if total_docs > 0 else 0.0,
        },
        **eval_out,
        "per_class_at_95": per_class_95,
        "per_class_at_98": per_class_98,
        "silent_failures_at_95": sf_95,
        "silent_failures_at_98": sf_98,
    }

    out_path = config.models_dir / "ood_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info(
        "RVL-CDIP-N OOD eval complete (Model C acc=%.4f, @95 cov=%.2f%% auto_acc=%.2f%%, @98 cov=%.2f%% auto_acc=%.2f%%)",
        result["test_metrics"]["model_c_fusion"]["after_calibration"]["accuracy"],
        result["routing_eval"]["model_c_fusion"]["at_95_threshold"]["coverage"] * 100.0,
        (result["routing_eval"]["model_c_fusion"]["at_95_threshold"]["auto_accuracy"] or 0.0) * 100.0,
        result["routing_eval"]["model_c_fusion"]["at_98_threshold"]["coverage"] * 100.0,
        (result["routing_eval"]["model_c_fusion"]["at_98_threshold"]["auto_accuracy"] or 0.0) * 100.0,
    )
    return result
