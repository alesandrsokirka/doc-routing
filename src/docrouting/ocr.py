"""Cached multiprocessing Tesseract OCR extractor."""

from __future__ import annotations

import csv
import logging
import os
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytesseract
from PIL import Image

from docrouting.config import DocRoutingConfig

logger = logging.getLogger(__name__)

OCR_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("char_count", pa.int64(), nullable=False),
        pa.field("word_count", pa.int64(), nullable=False),
        pa.field("ocr_mean_confidence", pa.float64(), nullable=True),
        pa.field("extraction_seconds", pa.float64(), nullable=False),
        pa.field("is_near_empty", pa.bool_(), nullable=False),
        pa.field("extracted_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)


@dataclass(frozen=True)
class OcrRunResult:
    """Summary metrics for an OCR extraction pass."""

    total_manifest_docs: int
    processed_new: int
    skipped_cached: int
    near_empty_count: int
    total_ocr_cpu_seconds: float
    wall_seconds: float
    cache_path: Path


def parse_tesseract_data(data: dict[str, list[Any]]) -> tuple[str, int, float | None]:
    """Reconstruct line-broken text, word count, and mean confidence from image_to_data."""
    texts = data.get("text", [])
    confs = data.get("conf", [])
    blocks = data.get("block_num", [])
    pars = data.get("par_num", [])
    lines = data.get("line_num", [])

    line_tokens: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    line_order: list[tuple[int, int, int]] = []
    valid_confs: list[float] = []
    word_count = 0

    for idx, raw_word in enumerate(texts):
        word = str(raw_word).strip() if raw_word is not None else ""
        if not word:
            continue
        word_count += 1

        line_key = (
            int(blocks[idx]) if idx < len(blocks) else 0,
            int(pars[idx]) if idx < len(pars) else 0,
            int(lines[idx]) if idx < len(lines) else idx,
        )
        if line_key not in line_tokens:
            line_order.append(line_key)
        line_tokens[line_key].append(word)

        if idx < len(confs):
            try:
                conf_val = float(confs[idx])
                if conf_val >= 0.0:
                    valid_confs.append(conf_val)
            except (TypeError, ValueError):
                pass

    extracted_text = "\n".join(" ".join(line_tokens[key]) for key in line_order).strip()
    mean_conf = round(sum(valid_confs) / len(valid_confs), 4) if valid_confs else None
    return extracted_text, word_count, mean_conf


def extract_image_ocr(
    image_path: str,
    tesseract_cmd: str | None = None,
) -> tuple[str, int, int, float | None, float]:
    """Run Tesseract OCR on a single image and return text, counts, confidence, and duration."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    t0 = time.perf_counter()
    with Image.open(image_path) as img:
        rgb_or_gray = img if img.mode in ("L", "RGB") else img.convert("L")
        data = pytesseract.image_to_data(
            rgb_or_gray,
            output_type=pytesseract.Output.DICT,
            config="--oem 1 --psm 3",
        )
    elapsed = round(time.perf_counter() - t0, 4)
    text, word_count, mean_conf = parse_tesseract_data(data)
    return text, len(text), word_count, mean_conf, elapsed


def _worker_extract(task: tuple[str, str | None]) -> tuple[str, int, int, float | None, float]:
    image_path, tesseract_cmd = task
    return extract_image_ocr(image_path, tesseract_cmd)


def _load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run `python -m docrouting fetch` first."
        )
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _parse_utc_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    raise TypeError(f"Unsupported timestamp value: {value!r}")


def _load_existing_cache(cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not cache_path.exists():
        return {}
    table = pq.read_table(cache_path)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in table.to_pylist():
        row["extracted_at"] = _parse_utc_timestamp(row["extracted_at"])
        key = (str(row["doc_id"]), str(row["sha256"]))
        records[key] = row
    return records


def migrate_ocr_timestamps(cache_path: Path) -> bool:
    """Convert legacy string extracted_at column in ocr.parquet to UTC timestamp."""
    if not cache_path.exists():
        return False
    table = pq.read_table(cache_path)
    if table.schema.field("extracted_at").type == pa.timestamp("us", tz="UTC"):
        return False
    rows = table.to_pylist()
    for row in rows:
        row["extracted_at"] = _parse_utc_timestamp(row["extracted_at"])
    _write_cache_atomic(rows, cache_path)
    return True


def _write_cache_atomic(rows: list[dict[str, Any]], cache_path: Path) -> None:
    sorted_rows = sorted(rows, key=lambda r: (str(r["split"]), str(r["label"]), str(r["doc_id"])))
    columns = {field.name: [row[field.name] for row in sorted_rows] for field in OCR_SCHEMA}
    arrays = [pa.array(columns[field.name], type=field.type) for field in OCR_SCHEMA]
    table = pa.Table.from_arrays(arrays, schema=OCR_SCHEMA)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, cache_path)


def run_ocr(
    config: DocRoutingConfig,
    *,
    ocr_fn: Callable[[Path], tuple[str, int, int, float | None, float]] | None = None,
) -> OcrRunResult:
    """Extract text for uncached manifest documents and persist results to ocr.parquet."""
    t0 = time.monotonic()
    manifest_rows = _load_manifest(config.manifest_path)
    cached_by_key = _load_existing_cache(config.ocr_cache_path)

    pending: list[dict[str, str]] = []
    retained: dict[tuple[str, str], dict[str, Any]] = {}
    for row in manifest_rows:
        key = (row["doc_id"], row["sha256"])
        if key in cached_by_key:
            retained[key] = cached_by_key[key]
        else:
            pending.append(row)

    skipped_cached = len(retained)
    if not pending:
        near_empty_count = sum(1 for r in retained.values() if bool(r["is_near_empty"]))
        total_cpu = round(sum(float(r["extraction_seconds"]) for r in retained.values()), 3)
        wall = round(time.monotonic() - t0, 3)
        logger.info(
            "OCR cache up to date: processed=0, skipped_cached=%d, wall=%.3fs",
            skipped_cached,
            wall,
        )
        return OcrRunResult(
            total_manifest_docs=len(manifest_rows),
            processed_new=0,
            skipped_cached=skipped_cached,
            near_empty_count=near_empty_count,
            total_ocr_cpu_seconds=total_cpu,
            wall_seconds=wall,
            cache_path=config.ocr_cache_path,
        )

    extracted_at = datetime.now(timezone.utc)
    if ocr_fn is not None:
        results = [ocr_fn(Path(row["image_path"])) for row in pending]
    else:
        tesseract_cmd = config.resolve_tesseract_cmd()
        tasks = [(row["image_path"], tesseract_cmd) for row in pending]
        results = []
        with ProcessPoolExecutor(max_workers=config.ocr_workers) as pool:
            for idx, res in enumerate(pool.map(_worker_extract, tasks, chunksize=8), start=1):
                results.append(res)
                if idx % 500 == 0 or idx == len(tasks):
                    logger.info("OCR progress: %d / %d new images", idx, len(tasks))

    for row, (text, char_count, word_count, mean_conf, ext_sec) in zip(pending, results):
        key = (row["doc_id"], row["sha256"])
        retained[key] = {
            "doc_id": row["doc_id"],
            "sha256": row["sha256"],
            "split": row["split"],
            "label": row["label"],
            "text": text,
            "char_count": int(char_count),
            "word_count": int(word_count),
            "ocr_mean_confidence": float(mean_conf) if mean_conf is not None else None,
            "extraction_seconds": float(ext_sec),
            "is_near_empty": bool(char_count < config.near_empty_char_threshold),
            "extracted_at": extracted_at,
        }

    all_rows = list(retained.values())
    _write_cache_atomic(all_rows, config.ocr_cache_path)

    near_empty_count = sum(1 for r in all_rows if bool(r["is_near_empty"]))
    total_cpu = round(sum(float(r["extraction_seconds"]) for r in all_rows), 3)
    wall = round(time.monotonic() - t0, 3)

    logger.info(
        "OCR completed: processed_new=%d, skipped_cached=%d, near_empty=%d, wall=%.3fs, cpu=%.3fs",
        len(pending),
        skipped_cached,
        near_empty_count,
        wall,
        total_cpu,
    )
    return OcrRunResult(
        total_manifest_docs=len(manifest_rows),
        processed_new=len(pending),
        skipped_cached=skipped_cached,
        near_empty_count=near_empty_count,
        total_ocr_cpu_seconds=total_cpu,
        wall_seconds=wall,
        cache_path=config.ocr_cache_path,
    )
