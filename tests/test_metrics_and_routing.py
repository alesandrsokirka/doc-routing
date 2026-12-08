"""Unit tests for metrics, CIs, calibration, routing thresholds, and embedding cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from docrouting.embeddings import EMBEDDING_DIM, extract_embeddings
from docrouting.fetch import write_manifest
from docrouting.metrics import (
    bootstrap_ci_classification,
    bootstrap_ci_coverage,
    expected_calibration_error,
    multiclass_brier_score,
    wilson_interval,
)
from docrouting.models import MulticlassProbCalibrator
from docrouting.routing import (
    confidence_margin,
    confidence_top1,
    evaluate_at_threshold,
    evaluate_per_slice_routing,
    select_threshold_for_target_accuracy,
)
from tests.conftest import create_sample_png


def test_brier_and_ece_on_synthetic_inputs() -> None:
    y = np.array([0, 1, 1, 0])
    perfect = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ]
    )
    assert multiclass_brier_score(y, perfect) == pytest.approx(0.0)
    assert expected_calibration_error(y, perfect, n_bins=10) == pytest.approx(0.0)

    # Constant 0.8 confidence for class 0, but only 50% correct (2/4) -> ECE = |0.5 - 0.8| = 0.3
    probs = np.array(
        [
            [0.8, 0.2],
            [0.8, 0.2],
            [0.8, 0.2],
            [0.8, 0.2],
        ]
    )
    assert multiclass_brier_score(y, probs) == pytest.approx(0.68)
    assert expected_calibration_error(y, probs, n_bins=10) == pytest.approx(0.30)


def test_wilson_and_bootstrap_intervals() -> None:
    assert wilson_interval(0, 0) == (None, None)
    lo, hi = wilson_interval(19, 20)
    assert lo is not None and hi is not None
    assert 0.75 < lo < 0.95 < hi < 1.0

    # Even when k == n, Wilson upper bound is 1.0 and lower bound < 1.0
    lo_full, hi_full = wilson_interval(10, 10)
    assert lo_full is not None and hi_full is not None
    assert 0.70 < lo_full < 1.0 and hi_full == pytest.approx(1.0)

    y = np.array([0, 1, 2, 0, 1, 2] * 5)
    y_pred = np.array([0, 1, 2, 0, 1, 0] * 5)
    cis = bootstrap_ci_classification(y, y_pred, n_resamples=200, seed=42)
    assert 0.0 <= cis["accuracy"][0] <= cis["accuracy"][1] <= 1.0
    assert 0.0 <= cis["macro_f1"][0] <= cis["macro_f1"][1] <= 1.0

    cov_lo, cov_hi = bootstrap_ci_coverage(np.array([True, False, True, True]), n_resamples=200, seed=42)
    assert 0.0 <= cov_lo <= cov_hi <= 1.0


def test_confidence_top1_and_margin_synthetic() -> None:
    probs = np.array(
        [
            [0.70, 0.20, 0.10],
            [0.45, 0.40, 0.15],
        ]
    )
    assert np.allclose(confidence_top1(probs), [0.70, 0.45])
    assert np.allclose(confidence_margin(probs), [0.50, 0.05])


def test_threshold_selection_uses_validation_only_and_respects_near_empty_mask() -> None:
    y_val = np.array([0] * 10)
    pred_val = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    conf_val = np.array([0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.60, 0.55, 0.99, 0.98])
    near_empty_val = np.array([False] * 8 + [True, True])
    eligible_val = ~near_empty_val

    sel = select_threshold_for_target_accuracy(
        y_val,
        pred_val,
        conf_val,
        target_accuracy=0.95,
        eligible_mask=eligible_val,
        min_auto_docs=3,
    )
    assert sel["target_achieved"] is True
    assert sel["threshold"] <= 0.82
    assert sel["threshold"] > 0.60
    assert sel["val_auto_count"] == 6
    assert sel["val_accuracy"] == pytest.approx(1.0)

    y_test = np.array([0, 0, 1])
    pred_test = np.array([0, 0, 0])
    conf_test = np.array([0.91, 0.99, 0.99])
    elig_test = np.array([True, False, True])

    res = evaluate_at_threshold(y_test, pred_test, conf_test, sel["threshold"], eligible_mask=elig_test)
    assert res["auto_count"] == 2
    assert res["human_review_count"] == 1
    assert res["auto_accuracy"] == pytest.approx(0.5)


def test_per_slice_routing_uses_model_b_threshold_for_near_empty() -> None:
    # 2 text-bearing docs, 2 near-empty docs
    y_true = np.array([0, 1, 0, 1])
    is_ne = np.array([False, False, True, True])

    probs_text_slice = np.array(
        [
            [0.90, 0.10],  # >= 0.85 -> auto-routed, correct
            [0.60, 0.40],  # < 0.85 -> review
            [0.95, 0.05],  # ignored because is_ne=True
            [0.95, 0.05],  # ignored because is_ne=True
        ]
    )
    probs_near_empty_slice = np.array(
        [
            [0.50, 0.50],  # ignored because is_ne=False
            [0.50, 0.50],  # ignored because is_ne=False
            [0.98, 0.02],  # >= 0.95 -> auto-routed via Model B, correct
            [0.10, 0.90],  # < 0.95 (even though >= 0.85!) -> sent to review!
        ]
    )

    out = evaluate_per_slice_routing(
        y_true,
        probs_text_slice,
        probs_near_empty_slice,
        is_ne,
        threshold_text_slice=0.85,
        threshold_near_empty_slice=0.95,
        n_resamples=200,
    )
    assert out["auto_count"] == 2
    assert out["human_review_count"] == 2
    assert out["auto_accuracy"] == pytest.approx(1.0)
    assert out["near_empty_slice"]["auto_count"] == 1
    assert out["near_empty_slice"]["human_review_count"] == 1
    assert out["near_empty_slice"]["auto_accuracy"] == pytest.approx(1.0)


def test_multiclass_prob_calibrator_outputs_valid_distributions() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 3, size=60)
    raw = rng.dirichlet([1.5, 1.5, 1.5], size=60)

    for method in ("sigmoid", "isotonic"):
        cal = MulticlassProbCalibrator(method=method).fit(raw, y)
        out = cal.predict_proba(raw)
        assert out.shape == raw.shape
        assert np.all(out > 0.0)
        assert np.allclose(out.sum(axis=1), 1.0)


def test_embedding_cache_idempotent_and_sha256_invalidation(tmp_path: Path) -> None:
    manifest_path = tmp_path / "data" / "manifest.csv"
    cache_path = tmp_path / "data" / "embeddings" / "resnet18.parquet"

    rows = []
    for i in (1, 2):
        img = tmp_path / "data" / "images" / f"doc_{i}.png"
        w, h, sha = create_sample_png(img, color=120 + i)
        rows.append(
            {
                "doc_id": f"doc_{i}",
                "split": "train",
                "label": "invoice",
                "source_index": i,
                "image_path": img.as_posix(),
                "width": w,
                "height": h,
                "sha256": sha,
            }
        )
    write_manifest(rows, manifest_path)

    call_batches: list[int] = []

    def fake_embed(paths: list[Path]) -> np.ndarray:
        call_batches.append(len(paths))
        return np.ones((len(paths), EMBEDDING_DIM), dtype=np.float32)

    emb1, st1 = extract_embeddings(rows, cache_path, embed_fn=fake_embed)
    assert st1.computed_new == 2
    assert st1.skipped_cached == 0
    assert len(emb1) == 2

    emb2, st2 = extract_embeddings(rows, cache_path, embed_fn=fake_embed)
    assert st2.computed_new == 0
    assert st2.skipped_cached == 2
    assert call_batches == [2]
    assert len(emb2) == 2

    _, _, new_sha = create_sample_png(Path(rows[0]["image_path"]), color=10)
    rows[0]["sha256"] = new_sha
    emb3, st3 = extract_embeddings(rows, cache_path, embed_fn=fake_embed)
    assert st3.computed_new == 1
    assert st3.skipped_cached == 1
    assert call_batches == [2, 1]
    assert (rows[0]["doc_id"], new_sha) in emb3
