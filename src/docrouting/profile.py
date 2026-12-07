"""Generate docs/data_profile.md from manifest.csv and ocr.parquet."""

from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _quantile(sorted_vals: list[float | int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(sorted_vals[low])
    weight = pos - low
    return float(sorted_vals[low]) * (1.0 - weight) + float(sorted_vals[high]) * weight


def _mean(vals: list[float | int]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def generate_data_profile(
    manifest_path: Path,
    ocr_path: Path,
    output_path: Path,
    *,
    near_empty_threshold: int = 20,
    dataset_repo: str = "chainyo/rvl-cdip",
) -> str:
    """Compute subset, timing, character-count, and OCR confidence profile as Markdown."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")
    if not ocr_path.exists():
        raise FileNotFoundError(f"OCR cache not found at {ocr_path}")

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    ocr_table = pq.read_table(ocr_path)
    ocr_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ocr_table.to_pylist():
        ocr_by_key[(str(row["doc_id"]), str(row["sha256"]))] = row

    joined: list[dict[str, Any]] = []
    for m_row in manifest_rows:
        key = (m_row["doc_id"], m_row["sha256"])
        ocr_row = ocr_by_key.get(key)
        if ocr_row is not None:
            joined.append({**m_row, **ocr_row})

    if not joined:
        raise RuntimeError("No joined records found between manifest.csv and ocr.parquet.")

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "test": 0})
    class_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in joined:
        label = str(row["label"])
        split = str(row["split"])
        if split in ("train", "test"):
            split_counts[label][split] += 1
        class_rows[label].append(row)

    classes_sorted = sorted(class_rows.keys())
    all_times = sorted(float(r["extraction_seconds"]) for r in joined)
    all_chars = sorted(int(r["char_count"]) for r in joined)
    all_confs = [float(r["ocr_mean_confidence"]) for r in joined if r["ocr_mean_confidence"] is not None]
    all_near_empty = sum(1 for r in joined if bool(r["is_near_empty"]))

    total_train = sum(split_counts[c]["train"] for c in classes_sorted)
    total_test = sum(split_counts[c]["test"] for c in classes_sorted)
    total_docs = len(joined)
    total_cpu_sec = sum(all_times)

    generated_at = datetime.now(timezone.utc)
    lines: list[str] = [
        "# RVL-CDIP Subset & OCR Data Profile",
        "",
        f"- **Generated at (UTC)**: `{generated_at.isoformat()}`",
        f"- **Source dataset**: `{dataset_repo}`",
        f"- **Documents profiled**: `{total_docs:,}` (`train`: `{total_train:,}`, `test`: `{total_test:,}`)",
        f"- **Classes**: `{len(classes_sorted)}`",
        f"- **Near-empty threshold**: `< {near_empty_threshold}` characters",
        "",
        "## 1. Documents per Class and Split",
        "",
        "| Class | Train | Test | Total |",
        "|---|---:|---:|---:|",
    ]
    for label in classes_sorted:
        tr = split_counts[label]["train"]
        te = split_counts[label]["test"]
        lines.append(f"| `{label}` | {tr:,} | {te:,} | {tr + te:,} |")
    lines.append(f"| **Total** | **{total_train:,}** | **{total_test:,}** | **{total_docs:,}** |")

    lines.extend(
        [
            "",
            "## 2. OCR Extraction Timing",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Total per-page OCR CPU time | {total_cpu_sec:,.2f} s ({total_cpu_sec / 60.0:.2f} min) |",
            f"| Mean per page | {_mean(all_times):.3f} s |",
            f"| Median per page | {_quantile(all_times, 0.5):.3f} s |",
            f"| P95 per page | {_quantile(all_times, 0.95):.3f} s |",
            f"| Max per page | {all_times[-1]:.3f} s |",
            "",
            "## 3. Character Count Distribution, Near-Empty Rate & Mean OCR Confidence",
            "",
            f"| Class | Docs | Min | P25 | Median | P75 | P95 | Max | Mean Chars | Near-Empty (<{near_empty_threshold}) | Near-Empty % | Mean Conf |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for label in classes_sorted:
        rows = class_rows[label]
        chars = sorted(int(r["char_count"]) for r in rows)
        confs = [float(r["ocr_mean_confidence"]) for r in rows if r["ocr_mean_confidence"] is not None]
        ne_cnt = sum(1 for r in rows if bool(r["is_near_empty"]))
        ne_pct = 100.0 * ne_cnt / len(rows)
        conf_str = f"{_mean(confs):.2f}" if confs else "N/A"
        lines.append(
            f"| `{label}` | {len(rows):,} | {chars[0]:,} | {_quantile(chars, 0.25):,.0f} | "
            f"{_quantile(chars, 0.5):,.0f} | {_quantile(chars, 0.75):,.0f} | "
            f"{_quantile(chars, 0.95):,.0f} | {chars[-1]:,} | {_mean(chars):,.1f} | "
            f"{ne_cnt:,} | {ne_pct:.2f}% | {conf_str} |"
        )

    overall_ne_pct = 100.0 * all_near_empty / total_docs
    overall_conf_str = f"{_mean(all_confs):.2f}" if all_confs else "N/A"
    lines.append(
        f"| **Overall** | **{total_docs:,}** | **{all_chars[0]:,}** | **{_quantile(all_chars, 0.25):,.0f}** | "
        f"**{_quantile(all_chars, 0.5):,.0f}** | **{_quantile(all_chars, 0.75):,.0f}** | "
        f"**{_quantile(all_chars, 0.95):,.0f}** | **{all_chars[-1]:,}** | **{_mean(all_chars):,.1f}** | "
        f"**{all_near_empty:,}** | **{overall_ne_pct:.2f}%** | **{overall_conf_str}** |"
    )
    lines.append("")

    markdown = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".md.tmp")
    tmp_path.write_text(markdown, encoding="utf-8")
    os.replace(tmp_path, output_path)
    return markdown
