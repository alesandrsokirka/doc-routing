"""Streaming stratified subset fetcher for RVL-CDIP on Hugging Face."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests
from PIL import Image

from docrouting.config import DocRoutingConfig

logger = logging.getLogger(__name__)

RVL_CDIP_CLASSES: tuple[str, ...] = (
    "advertisement",
    "budget",
    "email",
    "file_folder",
    "form",
    "handwritten",
    "invoice",
    "letter",
    "memo",
    "news_article",
    "presentation",
    "questionnaire",
    "resume",
    "scientific_publication",
    "scientific_report",
    "specification",
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "split",
    "label",
    "source_index",
    "image_path",
    "width",
    "height",
    "sha256",
)


@dataclass(frozen=True)
class ShardMeta:
    """Metadata extracted from a remote Parquet shard footer."""

    path: str
    url: str
    size_bytes: int
    num_rows: int
    start_index: int
    label_min: int
    label_max: int


@dataclass(frozen=True)
class FetchResult:
    """Summary metrics returned after building the stratified local subset."""

    total_docs: int
    train_docs: int
    test_docs: int
    shards_downloaded: int
    bytes_downloaded: int
    duration_seconds: float
    manifest_path: Path


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests."""

    def __init__(
        self,
        url: str,
        size: int,
        session: requests.Session | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._url = url
        self._size = size
        self._pos = 0
        self._timeout = timeout
        self._session = session or requests.Session()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        end = min(self._size - 1, self._pos + size - 1)
        if end < self._pos:
            return b""

        for attempt in range(4):
            try:
                resp = self._session.get(
                    self._url,
                    headers={"Range": f"bytes={self._pos}-{end}"},
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                chunk = resp.content
                self._pos += len(chunk)
                return chunk
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (2**attempt))
        return b""


def _inspect_single_shard(
    repo_id: str,
    shard_path: str,
    size_bytes: int,
    timeout: float = 60.0,
) -> tuple[str, str, int, int, int, int]:
    """Read Parquet footer via HTTP Range to extract row count and label bounds."""
    resolve_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{shard_path}"
    session = requests.Session()
    head = session.head(resolve_url, allow_redirects=True, timeout=timeout)
    head.raise_for_status()
    final_url = head.url
    actual_size = int(head.headers.get("Content-Length", size_bytes))

    pf = pq.ParquetFile(HttpRangeFile(final_url, actual_size, session=session, timeout=timeout))
    meta = pf.metadata
    mins: list[int] = []
    maxs: list[int] = []
    for rg_idx in range(meta.num_row_groups):
        rg = meta.row_group(rg_idx)
        for col_idx in range(rg.num_columns):
            col = rg.column(col_idx)
            if col.path_in_schema == "label" and col.statistics is not None:
                mins.append(int(col.statistics.min))
                maxs.append(int(col.statistics.max))
    if not mins or not maxs:
        raise RuntimeError(f"Missing label column statistics in {shard_path}")
    return shard_path, final_url, actual_size, int(meta.num_rows), min(mins), max(maxs)


def inspect_split_shards(repo_id: str, split: str) -> list[ShardMeta]:
    """List and inspect all Parquet shards for a given Hugging Face dataset split."""
    tree_url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/data"
    resp = requests.get(tree_url, timeout=30)
    resp.raise_for_status()
    prefix = f"data/{split}-"
    raw_entries = sorted(
        (entry for entry in resp.json() if entry["path"].startswith(prefix) and entry["path"].endswith(".parquet")),
        key=lambda e: e["path"],
    )
    if not raw_entries:
        raise RuntimeError(f"No Parquet shards found for split '{split}' in {repo_id}.")

    inspected: list[tuple[str, str, int, int, int, int]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [
            pool.submit(_inspect_single_shard, repo_id, entry["path"], int(entry["size"]))
            for entry in raw_entries
        ]
        for fut in futures:
            inspected.append(fut.result())

    inspected.sort(key=lambda item: item[0])
    shards: list[ShardMeta] = []
    running_start = 0
    for shard_path, final_url, size_bytes, num_rows, lmin, lmax in inspected:
        shards.append(
            ShardMeta(
                path=shard_path,
                url=final_url,
                size_bytes=size_bytes,
                num_rows=num_rows,
                start_index=running_start,
                label_min=lmin,
                label_max=lmax,
            )
        )
        running_start += num_rows
    return shards


def select_stratified_shards(
    shards: list[ShardMeta],
    per_class: int,
    seed: int,
    num_classes: int = len(RVL_CDIP_CLASSES),
) -> dict[int, list[ShardMeta]]:
    """Select minimal shards covering each class deterministically."""
    selected: dict[int, list[ShardMeta]] = {}
    for class_idx in range(num_classes):
        covering = [s for s in shards if s.label_min <= class_idx <= s.label_max]
        if not covering:
            raise RuntimeError(f"No shards cover class index {class_idx}")
        pure = [s for s in covering if s.label_min == class_idx == s.label_max and s.num_rows >= per_class]
        if pure:
            rng = random.Random(seed + class_idx)
            selected[class_idx] = [rng.choice(pure)]
        else:
            selected[class_idx] = covering
    return selected


def _read_shard_labels(shard: ShardMeta) -> list[int]:
    """Read only the label column of a remote shard via HTTP Range."""
    pf = pq.ParquetFile(HttpRangeFile(shard.url, shard.size_bytes))
    tbl = pf.read(columns=["label"])
    return [int(v) for v in tbl.column("label").to_pylist()]


def _download_shard_bytes(shard: ShardMeta) -> bytes:
    """Stream one Parquet shard into memory with retries."""
    session = requests.Session()
    for attempt in range(4):
        try:
            resp = session.get(shard.url, stream=True, timeout=180)
            resp.raise_for_status()
            buf = io.BytesIO()
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    buf.write(chunk)
            return buf.getvalue()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Failed downloading {shard.path}")


def write_manifest(rows: list[dict[str, Any]], manifest_path: Path) -> None:
    """Write manifest CSV atomically sorted by (split, label, source_index)."""
    sorted_rows = sorted(
        rows,
        key=lambda r: (str(r["split"]), str(r["label"]), int(r["source_index"])),
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        writer.writerows(sorted_rows)
    os.replace(tmp_path, manifest_path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_subset(config: DocRoutingConfig, *, force: bool = False) -> FetchResult:
    """Stream a stratified RVL-CDIP subset (train + test) and write manifest.csv."""
    t0 = time.monotonic()
    manifest_rows: list[dict[str, Any]] = []
    shards_downloaded = 0
    bytes_downloaded = 0
    split_counts = {"train": 0, "test": 0}

    for split, per_class in (("train", config.train_per_class), ("test", config.test_per_class)):
        logger.info("Inspecting %s shards in %s", split, config.dataset_repo)
        shards = inspect_split_shards(config.dataset_repo, split)
        class_to_shards = select_stratified_shards(shards, per_class=per_class, seed=config.seed)

        unique_shards = {s.path: s for shard_list in class_to_shards.values() for s in shard_list}
        shard_labels: dict[str, list[int]] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {path: pool.submit(_read_shard_labels, shard) for path, shard in unique_shards.items()}
            for path, fut in futs.items():
                shard_labels[path] = fut.result()

        # Map shard_path -> list of (local_row_idx, source_index, class_idx)
        targets_by_shard: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for class_idx in range(len(RVL_CDIP_CLASSES)):
            candidates: list[tuple[str, int, int]] = []
            for shard in class_to_shards[class_idx]:
                for local_idx, lbl in enumerate(shard_labels[shard.path]):
                    if lbl == class_idx:
                        candidates.append((shard.path, local_idx, shard.start_index + local_idx))
            if len(candidates) < per_class:
                raise RuntimeError(
                    f"Split '{split}' class '{RVL_CDIP_CLASSES[class_idx]}' has only {len(candidates)} rows (< {per_class})."
                )
            rng = random.Random(config.seed + (1000 if split == "test" else 0) + class_idx)
            chosen = rng.sample(candidates, per_class)
            for shard_path, local_idx, source_index in chosen:
                targets_by_shard[shard_path].append((local_idx, source_index, class_idx))

        for shard_path, items in sorted(targets_by_shard.items()):
            shard = unique_shards[shard_path]
            items.sort(key=lambda t: t[0])
            indices = [t[0] for t in items]
            raw_parquet = _download_shard_bytes(shard)
            shards_downloaded += 1
            bytes_downloaded += len(raw_parquet)

            table = pq.read_table(io.BytesIO(raw_parquet), columns=["image", "label"]).take(indices)
            del raw_parquet
            img_col = table.column("image").to_pylist()

            for (_local_idx, source_index, class_idx), img_obj in zip(items, img_col, strict=True):
                label_name = RVL_CDIP_CLASSES[class_idx]
                doc_id = f"{split}_{label_name}_{source_index:06d}"
                rel_path = Path("data") / "images" / split / label_name / f"{doc_id}.png"
                out_path = config.images_dir / split / label_name / f"{doc_id}.png"
                out_path.parent.mkdir(parents=True, exist_ok=True)

                if out_path.exists() and not force:
                    with Image.open(out_path) as existing_img:
                        width, height = existing_img.size
                    sha256 = _sha256_file(out_path)
                else:
                    with Image.open(io.BytesIO(img_obj["bytes"])) as pil_img:
                        width, height = pil_img.size
                        tmp_img = out_path.with_suffix(".png.tmp")
                        pil_img.save(tmp_img, format="PNG")
                    os.replace(tmp_img, out_path)
                    sha256 = _sha256_file(out_path)

                manifest_rows.append(
                    {
                        "doc_id": doc_id,
                        "split": split,
                        "label": label_name,
                        "source_index": source_index,
                        "image_path": rel_path.as_posix(),
                        "width": width,
                        "height": height,
                        "sha256": sha256,
                    }
                )
                split_counts[split] += 1

    write_manifest(manifest_rows, config.manifest_path)
    duration = round(time.monotonic() - t0, 3)
    logger.info(
        "Fetched %d train and %d test documents (%d shards, %.2f MB) in %.2fs",
        split_counts["train"],
        split_counts["test"],
        shards_downloaded,
        bytes_downloaded / (1024 * 1024),
        duration,
    )
    return FetchResult(
        total_docs=len(manifest_rows),
        train_docs=split_counts["train"],
        test_docs=split_counts["test"],
        shards_downloaded=shards_downloaded,
        bytes_downloaded=bytes_downloaded,
        duration_seconds=duration,
        manifest_path=config.manifest_path,
    )
