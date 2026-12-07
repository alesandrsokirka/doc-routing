"""Unit tests for OCR caching, sha256 invalidation, and near-empty flagging."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from docrouting.config import DocRoutingConfig
from docrouting.fetch import write_manifest
from docrouting.ocr import parse_tesseract_data, run_ocr
from tests.conftest import create_sample_png


def test_parse_tesseract_data_confidence_and_lines() -> None:
    sample = {
        "text": ["", "Invoice", "Number:", "", "12345", "Total"],
        "conf": ["-1", "95.0", "85.0", "-1", "90.0", "70.0"],
        "block_num": [1, 1, 1, 1, 1, 2],
        "par_num": [1, 1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 1, 1],
    }

    text, word_count, mean_conf = parse_tesseract_data(sample)

    assert text == "Invoice Number: 12345\nTotal"
    assert word_count == 4
    assert mean_conf == 85.0


def test_ocr_cache_idempotency_and_sha256_invalidation(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.csv"
    cache_path = tmp_path / "data" / "ocr" / "ocr.parquet"

    docs = [
        ("train_invoice_000001", "train", "invoice", 1, "Invoice #1001 total due $450.00", 88.0),
        ("train_memo_000002", "train", "memo", 2, "Short", 72.0),  # 5 chars -> near-empty
        ("test_letter_000003", "test", "letter", 3, "", None),  # 0 chars -> near-empty
    ]

    manifest_rows = []
    texts_by_path: dict[str, tuple[str, float | None]] = {}
    for doc_id, split, label, src_idx, text, conf in docs:
        img_path = tmp_path / "data" / "images" / split / label / f"{doc_id}.png"
        w, h, sha = create_sample_png(img_path, color=180 + src_idx)
        manifest_rows.append(
            {
                "doc_id": doc_id,
                "split": split,
                "label": label,
                "source_index": src_idx,
                "image_path": img_path.as_posix(),
                "width": w,
                "height": h,
                "sha256": sha,
            }
        )
        texts_by_path[img_path.as_posix()] = (text, conf)

    write_manifest(manifest_rows, manifest_path)

    cfg = DocRoutingConfig(
        _env_file=None,
        data_dir=tmp_path / "data",
        images_dir=tmp_path / "data" / "images",
        manifest_path=manifest_path,
        ocr_cache_path=cache_path,
        near_empty_char_threshold=20,
    )

    calls: list[str] = []

    def fake_ocr(path: Path) -> tuple[str, int, int, float | None, float]:
        calls.append(path.as_posix())
        txt, conf = texts_by_path[path.as_posix()]
        words = len(txt.split()) if txt else 0
        return txt, len(txt), words, conf, 0.12

    # Run 1: processes all 3 images
    res1 = run_ocr(cfg, ocr_fn=fake_ocr)
    assert res1.processed_new == 3
    assert res1.skipped_cached == 0
    assert res1.near_empty_count == 2
    assert len(calls) == 3

    # Run 2: idempotent rerun processes 0 new images
    res2 = run_ocr(cfg, ocr_fn=fake_ocr)
    assert res2.processed_new == 0
    assert res2.skipped_cached == 3
    assert res2.near_empty_count == 2
    assert len(calls) == 3

    # Modify image 2 bytes -> new sha256 invalidates only doc 2
    modified_img = Path(manifest_rows[1]["image_path"])
    _, _, new_sha = create_sample_png(modified_img, color=50)
    assert new_sha != manifest_rows[1]["sha256"]
    manifest_rows[1]["sha256"] = new_sha
    texts_by_path[modified_img.as_posix()] = ("Updated memo body with enough characters", 91.5)
    write_manifest(manifest_rows, manifest_path)

    res3 = run_ocr(cfg, ocr_fn=fake_ocr)
    assert res3.processed_new == 1
    assert res3.skipped_cached == 2
    assert res3.near_empty_count == 1
    assert len(calls) == 4


def test_near_empty_flag_boundary(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.csv"
    cache_path = tmp_path / "data" / "ocr" / "ocr.parquet"

    cases = [
        ("doc_19", "a" * 19, True),
        ("doc_20", "b" * 20, False),
    ]
    manifest_rows = []
    text_map = {}
    for idx, (doc_id, text, _) in enumerate(cases, start=1):
        img_path = tmp_path / "data" / "images" / "train" / "form" / f"{doc_id}.png"
        w, h, sha = create_sample_png(img_path, color=100 + idx)
        manifest_rows.append(
            {
                "doc_id": doc_id,
                "split": "train",
                "label": "form",
                "source_index": idx,
                "image_path": img_path.as_posix(),
                "width": w,
                "height": h,
                "sha256": sha,
            }
        )
        text_map[img_path.as_posix()] = text
    write_manifest(manifest_rows, manifest_path)

    cfg = DocRoutingConfig(
        _env_file=None,
        data_dir=tmp_path / "data",
        images_dir=tmp_path / "data" / "images",
        manifest_path=manifest_path,
        ocr_cache_path=cache_path,
        near_empty_char_threshold=20,
    )
    run_ocr(
        cfg,
        ocr_fn=lambda p: (text_map[p.as_posix()], len(text_map[p.as_posix()]), 1, 80.0, 0.05),
    )

    table = pq.read_table(cache_path)
    by_id = {row["doc_id"]: row["is_near_empty"] for row in table.to_pylist()}
    assert by_id == {"doc_19": True, "doc_20": False}
