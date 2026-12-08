"""Offline unit tests for RVL-CDIP-N out-of-distribution mapping and silent-failure analysis."""

from __future__ import annotations

import numpy as np
import pytest

from docrouting.fetch import RVL_CDIP_CLASSES
from docrouting.metrics import classification_metrics
from docrouting.ood import (
    ABSENT_FROM_RVL_CDIP_N,
    RVL_CDIP_N_CLASSES,
    analyze_silent_failures,
    map_ood_label_to_id_index,
)


def test_map_ood_label_to_id_index_maps_by_name_not_position() -> None:
    assert len(RVL_CDIP_N_CLASSES) == 12
    assert set(ABSENT_FROM_RVL_CDIP_N) == {
        "advertisement",
        "file_folder",
        "presentation",
        "scientific_report",
    }
    for ood_idx, expected_name in enumerate(RVL_CDIP_N_CLASSES):
        name, id_idx = map_ood_label_to_id_index(ood_idx)
        assert name == expected_name
        assert RVL_CDIP_CLASSES[id_idx] == expected_name
    # Confirm shifted index: budget is 0 in RVL-CDIP-N, 1 in 16-class RVL-CDIP
    assert map_ood_label_to_id_index(0) == ("budget", 1)
    with pytest.raises(ValueError):
        map_ood_label_to_id_index(12)


def test_classification_metrics_handles_12_of_16_classes_consistently() -> None:
    # Only classes 1 (budget) and 2 (email) exist in y_true, while model predicts 0 (absent) once
    y_true = np.array([1, 1, 2, 2, 1, 2], dtype=np.int64)
    probs = np.zeros((6, 16), dtype=np.float64)
    probs[0, 1] = 0.90
    probs[1, 0] = 0.85  # absent class predicted
    probs[2, 2] = 0.90
    probs[3, 2] = 0.90
    probs[4, 1] = 0.90
    probs[5, 1] = 0.80
    for i in range(6):
        probs[i] += 1e-4
        probs[i] /= probs[i].sum()

    res = classification_metrics(y_true, probs, with_ci=True, n_resamples=100, seed=42)
    f1_lo, f1_hi = res["macro_f1_ci_95"]
    # Bootstrap CI should bracket or tightly align with macro_f1 computed over unique y_true classes
    assert f1_lo <= res["macro_f1"] <= f1_hi or abs(res["macro_f1"] - 0.7333) < 0.05


def test_analyze_silent_failures_counts_errors_and_absent_predictions() -> None:
    y_true = np.array(
        [
            RVL_CDIP_CLASSES.index("invoice"),
            RVL_CDIP_CLASSES.index("invoice"),
            RVL_CDIP_CLASSES.index("budget"),
            RVL_CDIP_CLASSES.index("letter"),
        ],
        dtype=np.int64,
    )
    probs = np.full((4, 16), 0.005, dtype=np.float64)
    # 0: correct high-conf auto-process (~0.924)
    probs[0, RVL_CDIP_CLASSES.index("invoice")] = 0.92
    # 1: silent failure predicting absent class "advertisement" (~0.923)
    probs[1, RVL_CDIP_CLASSES.index("advertisement")] = 0.91
    # 2: near-empty doc below Model B threshold 0.96 (~0.919) -> rejected to human review
    probs[2, RVL_CDIP_CLASSES.index("form")] = 0.85
    # 3: low-conf text doc below threshold 0.78 (~0.40 after norm) -> rejected to human review
    probs[3, :] = 0.60 / 15.0
    probs[3, RVL_CDIP_CLASSES.index("memo")] = 0.40
    probs /= probs.sum(axis=1, keepdims=True)

    is_ne = np.array([False, False, True, False], dtype=bool)
    sf = analyze_silent_failures(y_true, probs, is_ne, threshold_text=0.78, threshold_ne=0.96)

    assert sf["auto_count"] == 2
    assert sf["silent_failure_count"] == 1
    assert sf["silent_failure_rate"] == pytest.approx(0.5)
    assert sf["absent_class_predictions_total"] == 1
    assert sf["absent_class_predictions_auto"] == 1
    assert sf["by_predicted_class"] == {"advertisement": 1}
    assert sf["top_confusion_pairs"][0]["true_label"] == "invoice"
    assert sf["top_confusion_pairs"][0]["predicted_label"] == "advertisement"
    assert sf["top_confusion_pairs"][0]["count"] == 1
