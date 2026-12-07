"""Deterministic stratified train / val / test split management."""

from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

SPLIT_COLUMNS: tuple[str, ...] = ("doc_id", "eval_split", "label")


def create_splits(
    manifest_path: Path,
    output_path: Path,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, int]:
    """Create disjoint stratified train / val / test splits and write data/splits.csv."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")

    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    train_pool = [r for r in rows if r["split"] == "train"]
    test_pool = [r for r in rows if r["split"] == "test"]
    if not train_pool or not test_pool:
        raise ValueError("Manifest must contain both 'train' and 'test' split rows.")

    train_indices = list(range(len(train_pool)))
    train_labels = [r["label"] for r in train_pool]

    fit_idx, val_idx = train_test_split(
        train_indices,
        test_size=val_fraction,
        stratify=train_labels,
        random_state=seed,
    )

    fit_set = set(fit_idx)
    val_set = set(val_idx)

    split_rows: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    doc_ids_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for idx, row in enumerate(train_pool):
        if idx in fit_set:
            eval_split = "train"
        elif idx in val_set:
            eval_split = "val"
        else:
            raise RuntimeError("Unexpected unmapped train pool index.")
        doc_id = row["doc_id"]
        doc_ids_by_split[eval_split].add(doc_id)
        counts[eval_split] += 1
        split_rows.append({"doc_id": doc_id, "eval_split": eval_split, "label": row["label"]})

    for row in test_pool:
        doc_id = row["doc_id"]
        doc_ids_by_split["test"].add(doc_id)
        counts["test"] += 1
        split_rows.append({"doc_id": doc_id, "eval_split": "test", "label": row["label"]})

    if (
        (doc_ids_by_split["train"] & doc_ids_by_split["val"])
        or (doc_ids_by_split["train"] & doc_ids_by_split["test"])
        or (doc_ids_by_split["val"] & doc_ids_by_split["test"])
    ):
        raise RuntimeError("Overlap detected across train, val, and test splits.")

    split_rows.sort(key=lambda r: (r["eval_split"], r["label"], r["doc_id"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SPLIT_COLUMNS))
        writer.writeheader()
        writer.writerows(split_rows)
    os.replace(tmp_path, output_path)

    return dict(counts)


def load_splits(splits_path: Path) -> dict[str, str]:
    """Load doc_id -> eval_split mapping from data/splits.csv."""
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found at {splits_path}")
    with splits_path.open("r", newline="", encoding="utf-8") as fh:
        return {row["doc_id"]: row["eval_split"] for row in csv.DictReader(fh)}
