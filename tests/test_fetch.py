"""Unit tests for RVL-CDIP stratified shard selection and manifest writing."""

from __future__ import annotations

import csv
from pathlib import Path

from docrouting.fetch import (
    MANIFEST_COLUMNS,
    RVL_CDIP_CLASSES,
    ShardMeta,
    select_stratified_shards,
    write_manifest,
)
from tests.conftest import create_sample_png


def test_select_stratified_shards_deterministic_and_covers_all_classes() -> None:
    shards = []
    for c in range(len(RVL_CDIP_CLASSES)):
        shards.append(
            ShardMeta(
                path=f"data/train-{c * 2:05d}.parquet",
                url=f"https://example.test/{c * 2}",
                size_bytes=1000,
                num_rows=2500,
                start_index=c * 5000,
                label_min=c,
                label_max=c,
            )
        )
        shards.append(
            ShardMeta(
                path=f"data/train-{c * 2 + 1:05d}.parquet",
                url=f"https://example.test/{c * 2 + 1}",
                size_bytes=1000,
                num_rows=2500,
                start_index=c * 5000 + 2500,
                label_min=c,
                label_max=c,
            )
        )

    sel1 = select_stratified_shards(shards, per_class=200, seed=42)
    sel2 = select_stratified_shards(shards, per_class=200, seed=42)

    assert len(sel1) == 16
    assert sel1 == sel2
    for c in range(16):
        assert len(sel1[c]) == 1
        assert sel1[c][0].label_min <= c <= sel1[c][0].label_max


def test_write_and_validate_manifest_columns_and_hashes(tmp_path: Path) -> None:
    img_path = tmp_path / "data" / "images" / "train" / "invoice" / "train_invoice_000001.png"
    w, h, sha = create_sample_png(img_path, size=(210, 300), color=200)

    manifest_path = tmp_path / "data" / "manifest.csv"
    write_manifest(
        [
            {
                "doc_id": "train_invoice_000001",
                "split": "train",
                "label": "invoice",
                "source_index": 1,
                "image_path": img_path.as_posix(),
                "width": w,
                "height": h,
                "sha256": sha,
            }
        ],
        manifest_path,
    )

    assert manifest_path.exists()
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == MANIFEST_COLUMNS
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["doc_id"] == "train_invoice_000001"
    assert rows[0]["width"] == "210"
    assert rows[0]["height"] == "300"
    assert len(rows[0]["sha256"]) == 64
