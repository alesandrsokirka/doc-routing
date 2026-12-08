"""Unit tests for deterministic stratified splitting and split disjointness."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from docrouting.fetch import RVL_CDIP_CLASSES, write_manifest
from docrouting.learning_curve import subsample_train_dataset
from docrouting.models import TextSample
from docrouting.splits import create_splits, load_splits
from docrouting.train_eval import SplitDataset
from tests.conftest import create_sample_png


def test_splits_deterministic_stratified_and_disjoint(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.csv"
    img_path = tmp_path / "data" / "images" / "dummy.png"
    w, h, sha = create_sample_png(img_path, size=(64, 64))

    rows = []
    idx = 0
    for label in RVL_CDIP_CLASSES[:4]:
        for _ in range(10):
            rows.append(
                {
                    "doc_id": f"train_{label}_{idx:04d}",
                    "split": "train",
                    "label": label,
                    "source_index": idx,
                    "image_path": img_path.as_posix(),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                }
            )
            idx += 1
        for _ in range(3):
            rows.append(
                {
                    "doc_id": f"test_{label}_{idx:04d}",
                    "split": "test",
                    "label": label,
                    "source_index": idx,
                    "image_path": img_path.as_posix(),
                    "width": w,
                    "height": h,
                    "sha256": sha,
                }
            )
            idx += 1

    write_manifest(rows, manifest_path)

    splits_a = tmp_path / "data" / "splits_a.csv"
    splits_b = tmp_path / "data" / "splits_b.csv"

    counts_a = create_splits(manifest_path, splits_a, val_fraction=0.2, seed=42)
    counts_b = create_splits(manifest_path, splits_b, val_fraction=0.2, seed=42)

    assert counts_a == {"train": 32, "val": 8, "test": 12}
    assert counts_a == counts_b

    map_a = load_splits(splits_a)
    map_b = load_splits(splits_b)
    assert map_a == map_b

    train_ids = {k for k, v in map_a.items() if v == "train"}
    val_ids = {k for k, v in map_a.items() if v == "val"}
    test_ids = {k for k, v in map_a.items() if v == "test"}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    with splits_a.open("r", newline="", encoding="utf-8") as fh:
        val_rows = [r for r in csv.DictReader(fh) if r["eval_split"] == "val"]
    # 20% of 10 per class across 4 classes = 2 per class
    for label in RVL_CDIP_CLASSES[:4]:
        assert sum(1 for r in val_rows if r["label"] == label) == 2


def test_subsample_train_dataset_stratified_and_deterministic() -> None:
    n_classes = 3
    per_class_pool = 10
    total = n_classes * per_class_pool
    y = np.array([c for c in range(n_classes) for _ in range(per_class_pool)], dtype=np.int64)
    ds = SplitDataset(
        doc_ids=[f"doc_{i}" for i in range(total)],
        y=y,
        text_sample=TextSample(
            texts=[f"text {i}" for i in range(total)],
            char_counts=np.full(total, 50.0),
            ocr_confidences=np.full(total, 80.0),
            is_near_empty=np.zeros(total, dtype=bool),
        ),
        embeddings=np.zeros((total, 4), dtype=np.float32),
    )

    s1 = subsample_train_dataset(ds, per_class=4, seed=42, num_classes=n_classes)
    s2 = subsample_train_dataset(ds, per_class=4, seed=42, num_classes=n_classes)
    s3 = subsample_train_dataset(ds, per_class=4, seed=43, num_classes=n_classes)

    assert s1.doc_ids == s2.doc_ids
    assert s1.doc_ids != s3.doc_ids
    assert len(s1.y) == 12
    for c in range(n_classes):
        assert int(np.sum(s1.y == c)) == 4
