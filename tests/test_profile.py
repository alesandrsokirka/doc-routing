"""Unit tests for docs/data_profile.md generation."""

from __future__ import annotations

from pathlib import Path

from docrouting.config import DocRoutingConfig
from docrouting.fetch import write_manifest
from docrouting.ocr import run_ocr
from docrouting.profile import generate_data_profile
from tests.conftest import create_sample_png


def test_generate_data_profile_renders_counts_timing_and_confidence(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.csv"
    cache_path = tmp_path / "data" / "ocr" / "ocr.parquet"
    output_path = tmp_path / "docs" / "data_profile.md"

    docs = [
        ("train_invoice_000001", "train", "invoice", 1, "Invoice amount $1,234.56", 90.0),
        ("test_invoice_000002", "test", "invoice", 2, "x" * 10, 60.0),
        ("train_email_000003", "train", "email", 3, "From: Alice To: Bob Subject: Update", 80.0),
    ]
    manifest_rows = []
    text_map = {}
    for doc_id, split, label, src_idx, text, conf in docs:
        img_path = tmp_path / "data" / "images" / split / label / f"{doc_id}.png"
        w, h, sha = create_sample_png(img_path, color=150 + src_idx)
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
        text_map[img_path.as_posix()] = (text, conf)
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
        ocr_fn=lambda p: (
            text_map[p.as_posix()][0],
            len(text_map[p.as_posix()][0]),
            len(text_map[p.as_posix()][0].split()),
            text_map[p.as_posix()][1],
            0.25,
        ),
    )

    markdown = generate_data_profile(manifest_path, cache_path, output_path, near_empty_threshold=20)

    assert output_path.exists()
    assert "`invoice` | 1 | 1 | 2" in markdown
    assert "`email` | 1 | 0 | 1" in markdown
    assert "0.75 s" in markdown
    assert "50.00% | 75.00" in markdown
    assert "0.00% | 80.00" in markdown
