"""Cached CPU ResNet-18 image embedding extractor."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 512
EMBEDDING_MODEL_NAME = "resnet18_imagenet1k_v1"

EMBEDDING_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("embedding", pa.list_(pa.float32(), EMBEDDING_DIM), nullable=False),
        pa.field("extracted_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)


@dataclass(frozen=True)
class EmbeddingRunResult:
    """Metrics returned from an embedding extraction/cache check pass."""

    total_docs: int
    computed_new: int
    skipped_cached: int
    wall_seconds: float
    cache_path: Path


def _load_existing_embeddings(cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not cache_path.exists():
        return {}
    table = pq.read_table(cache_path)
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in table.to_pylist():
        key = (str(row["doc_id"]), str(row["sha256"]))
        records[key] = row
    return records


def _write_embeddings_atomic(rows: list[dict[str, Any]], cache_path: Path) -> None:
    sorted_rows = sorted(rows, key=lambda r: (str(r["doc_id"]), str(r["sha256"])))
    columns = {field.name: [row[field.name] for row in sorted_rows] for field in EMBEDDING_SCHEMA}
    arrays = [pa.array(columns[field.name], type=field.type) for field in EMBEDDING_SCHEMA]
    table = pa.Table.from_arrays(arrays, schema=EMBEDDING_SCHEMA)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, cache_path)


def _compute_resnet18_batch(image_paths: list[Path], batch_size: int) -> np.ndarray:
    """Extract 512-d ResNet-18 embeddings on CPU."""
    import torch
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(min(12, os.cpu_count() or 4))
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()

    backbone = resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval()

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    rgb = img.convert("RGB")
                    tensors.append(preprocess(rgb))
            batch_tensor = torch.stack(tensors, dim=0)
            feats = backbone(batch_tensor).cpu().numpy().astype(np.float32)
            chunks.append(feats)
            done = start + len(batch_paths)
            if done % 512 == 0 or done == len(image_paths):
                logger.info("Embedding progress: %d / %d new images", done, len(image_paths))

    return np.vstack(chunks) if chunks else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


def extract_embeddings(
    manifest_rows: list[dict[str, str]],
    cache_path: Path,
    *,
    batch_size: int = 64,
    embed_fn: Callable[[list[Path]], np.ndarray] | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], EmbeddingRunResult]:
    """Load cached ResNet-18 embeddings and compute any missing (doc_id, sha256) rows."""
    t0 = time.monotonic()
    cached = _load_existing_embeddings(cache_path)

    retained: dict[tuple[str, str], dict[str, Any]] = {}
    pending: list[dict[str, str]] = []
    for row in manifest_rows:
        key = (row["doc_id"], row["sha256"])
        if key in cached:
            retained[key] = cached[key]
        else:
            pending.append(row)

    skipped_cached = len(retained)
    if pending:
        pending_paths = [Path(r["image_path"]) for r in pending]
        if embed_fn is not None:
            vectors = np.asarray(embed_fn(pending_paths), dtype=np.float32)
        else:
            vectors = _compute_resnet18_batch(pending_paths, batch_size=batch_size)

        if vectors.shape != (len(pending), EMBEDDING_DIM):
            raise ValueError(
                f"Expected embeddings shape {(len(pending), EMBEDDING_DIM)}, got {vectors.shape}"
            )

        extracted_at = datetime.now(timezone.utc)
        for row, vec in zip(pending, vectors):
            key = (row["doc_id"], row["sha256"])
            retained[key] = {
                "doc_id": row["doc_id"],
                "sha256": row["sha256"],
                "model_name": EMBEDDING_MODEL_NAME,
                "embedding": vec.tolist(),
                "extracted_at": extracted_at,
            }

        _write_embeddings_atomic(list(retained.values()), cache_path)

    wall = round(time.monotonic() - t0, 3)
    logger.info(
        "Embeddings ready: computed_new=%d, skipped_cached=%d, wall=%.3fs",
        len(pending),
        skipped_cached,
        wall,
    )

    emb_map = {
        key: np.asarray(rec["embedding"], dtype=np.float32)
        for key, rec in retained.items()
    }
    return emb_map, EmbeddingRunResult(
        total_docs=len(manifest_rows),
        computed_new=len(pending),
        skipped_cached=skipped_cached,
        wall_seconds=wall,
        cache_path=cache_path,
    )
