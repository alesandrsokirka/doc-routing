"""Generate evaluation charts under docs/img/ and docs/results.md."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-docrouting"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from docrouting.fetch import RVL_CDIP_CLASSES  # noqa: E402

MODEL_LABELS = {
    "model_a_text": "Model A (Text + OCR Meta)",
    "model_b_image": "Model B (ResNet-18 Image)",
    "model_c_fusion": "Model C (Late Fusion)",
}


def _plot_coverage_accuracy(eval_data: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    colors = {
        "model_a_text": "#1f77b4",
        "model_b_image": "#ff7f0e",
        "model_c_fusion": "#2ca02c",
    }
    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        pts = [
            p for p in eval_data["coverage_accuracy_curves"][key]
            if p["auto_accuracy"] is not None and p["auto_count"] >= 10
        ]
        covs = [p["coverage"] * 100.0 for p in pts]
        accs = [p["auto_accuracy"] * 100.0 for p in pts]
        ax.plot(covs, accs, label=MODEL_LABELS[key], linewidth=2.2, color=colors[key])

    ax.axhline(95.0, color="#666666", linestyle="--", linewidth=1.1, label="95% accuracy target")
    ax.axhline(98.0, color="#222222", linestyle=":", linewidth=1.2, label="98% accuracy target")
    ax.set_xlabel("Automation Coverage (% of test documents auto-routed)")
    ax.set_ylabel("Accuracy on Auto-Routed Documents (%)")
    ax.set_title("Coverage vs. Auto-Routed Accuracy (Test Set, n=800)")
    ax.set_xlim(0, 102)
    ax.set_ylim(60, 101)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_reliability_diagram(eval_data: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150, sharey=True)
    keys = ("model_a_text", "model_b_image", "model_c_fusion")
    for ax, key in zip(axes, keys):
        ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1.0, label="Perfect")
        for stage, color, marker, label in (
            ("before", "#d62728", "o", "Uncalibrated"),
            ("after", "#2ca02c", "s", "Sigmoid Calibrated"),
        ):
            bins = [b for b in eval_data["reliability_bins"][key][stage] if b["count"] > 0]
            xs = [b["mean_confidence"] for b in bins]
            ys = [b["accuracy"] for b in bins]
            ax.plot(xs, ys, marker=marker, linewidth=1.8, markersize=5, color=color, label=label)
        ece_b = eval_data["test_metrics"][key]["before_calibration"]["ece"]
        ece_a = eval_data["test_metrics"][key]["after_calibration"]["ece"]
        ax.set_title(f"{MODEL_LABELS[key]}\nECE: {ece_b:.3f} -> {ece_a:.3f}", fontsize=10)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle("Reliability Diagrams (Test Set, 10 Bins)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(eval_data: dict[str, Any], out_path: Path) -> None:
    cm = np.asarray(eval_data["confusion_matrix_model_c"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(10.5, 9.0), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(RVL_CDIP_CLASSES))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(RVL_CDIP_CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(RVL_CDIP_CLASSES, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Model C (Combined) Confusion Matrix on Test Set (n=800)")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=7,
                )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_class_coverage(eval_data: dict[str, Any], out_path: Path) -> None:
    rows = sorted(eval_data["per_class_at_98"], key=lambda r: r["coverage"])
    labels = [r["label"] for r in rows]
    covs = [r["coverage"] * 100.0 for r in rows]
    accs = [(r["auto_accuracy"] * 100.0) if r["auto_accuracy"] is not None else None for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=150)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, covs, color="#2b7bba", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Auto-Routed Coverage at 98% Validation Threshold (%)")
    ax.set_title("Model C Per-Class Auto-Routing Coverage on Test Set (50 docs/class)")
    ax.set_xlim(0, 114)
    ax.grid(axis="x", alpha=0.25)

    for bar, cov, acc in zip(bars, covs, accs):
        acc_txt = f" (acc {acc:.0f}%)" if acc is not None else " (all to review)"
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cov:.0f}%{acc_txt}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100.0:.2f}%" if val is not None else "N/A"


def generate_results_report(
    train_summary_path: Path,
    eval_results_path: Path,
    output_path: Path,
    charts_dir: Path,
) -> str:
    """Render docs/img/*.png charts and docs/results.md from train & eval artifacts."""
    train_data = json.loads(train_summary_path.read_text(encoding="utf-8"))
    eval_data = json.loads(eval_results_path.read_text(encoding="utf-8"))

    _plot_coverage_accuracy(eval_data, charts_dir / "coverage_accuracy_curves.png")
    _plot_reliability_diagram(eval_data, charts_dir / "reliability_diagram.png")
    _plot_confusion_matrix(eval_data, charts_dir / "confusion_matrix_combined_test.png")
    _plot_per_class_coverage(eval_data, charts_dir / "per_class_coverage_98.png")

    sc = train_data["split_counts"]
    hp = train_data["hyperparameters"]
    rt = train_data["runtimes_seconds"]
    sizes = train_data["artifact_sizes_bytes"]
    ne = eval_data["near_empty_eval"]

    lines: list[str] = [
        "# Document Routing Evaluation Results",
        "",
        f"- **Generated at (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Splits**: `train={sc['train']:,}`, `val={sc['val']:,}`, `test={sc['test']:,}` (`seed=42`, zero `doc_id` overlap)",
        f"- **Chosen hyperparameters (selected on `val`)**: Model A `C={hp['model_a_c']}`, Model B `C={hp['model_b_c']}`, Model C `text_weight={hp['model_c_text_weight']}` (`near_empty_fallback_to_image={hp['model_c_near_empty_fallback_to_image']}`)",
        f"- **Calibration**: `{hp['calibration_method']}` (Platt scaling fitted on `val`)",
        "",
        "## 1. Classification & Calibration Metrics (Held-Out Test Set, n=800)",
        "",
        "| Model | Stage | Accuracy | Macro-F1 | Brier Score | ECE (15 bins) | Log-Loss |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        for stage_key, stage_label in (
            ("before_calibration", "Before calibration"),
            ("after_calibration", "After calibration"),
        ):
            m = eval_data["test_metrics"][key][stage_key]
            lines.append(
                f"| {MODEL_LABELS[key]} | {stage_label} | {m['accuracy'] * 100.0:.2f}% | "
                f"{m['macro_f1']:.4f} | {m['brier_score']:.4f} | {m['ece']:.4f} | {m['log_loss']:.4f} |"
            )

    lines.extend(
        [
            "",
            "### Calibration Method Selection on Validation (5-fold OOF)",
            "",
            "| Model | Uncalibrated Brier / ECE | OOF Sigmoid Brier / ECE | OOF Isotonic Brier / ECE |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        cc = train_data["calibration_comparison_val"][key]
        u, s, i = cc["uncalibrated"], cc["oof_sigmoid"], cc["oof_isotonic"]
        lines.append(
            f"| {MODEL_LABELS[key]} | {u['brier_score']:.4f} / {u['ece']:.4f} | "
            f"{s['brier_score']:.4f} / {s['ece']:.4f} | {i['brier_score']:.4f} / {i['ece']:.4f} |"
        )

    conf_cmp = train_data["confidence_comparison_val"]
    t1_95, t1_98 = conf_cmp["top1"]["target_95"], conf_cmp["top1"]["target_98"]
    mg_95, mg_98 = conf_cmp["margin"]["target_95"], conf_cmp["margin"]["target_98"]

    lines.extend(
        [
            "",
            "## 2. Confidence Signal Comparison on Validation (Model C)",
            "",
            "| Confidence Signal | Target 95% Val Cov / Acc (t) | Target 98% Val Cov / Acc (t) |",
            "|---|---:|---:|",
            f"| Calibrated Top-1 Probability | {_fmt_pct(t1_95['val_coverage'])} / {_fmt_pct(t1_95['val_accuracy'])} (`t={t1_95['threshold']:.4f}`) | {_fmt_pct(t1_98['val_coverage'])} / {_fmt_pct(t1_98['val_accuracy'])} (`t={t1_98['threshold']:.4f}`) |",
            f"| Top-1 minus Top-2 Margin | {_fmt_pct(mg_95['val_coverage'])} / {_fmt_pct(mg_95['val_accuracy'])} (`t={mg_95['threshold']:.4f}`) | {_fmt_pct(mg_98['val_coverage'])} / {_fmt_pct(mg_98['val_accuracy'])} (`t={mg_98['threshold']:.4f}`) |",
            "",
            "## 3. Routing Evaluation on Held-Out Test Set (Thresholds Frozen from Validation)",
            "",
            "| Model | Target | Val Threshold | Test Auto-Routed | Test Human Review | Test Coverage | Test Auto Accuracy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    for key in ("model_a_text", "model_b_image", "model_c_fusion"):
        for target_key, eval_key, target_lbl in (
            ("target_95", "at_95_threshold", "95%"),
            ("target_98", "at_98_threshold", "98%"),
        ):
            th = train_data["chosen_thresholds"][key][target_key]["threshold"]
            ev = eval_data["routing_eval"][key][eval_key]
            lines.append(
                f"| {MODEL_LABELS[key]} | {target_lbl} | `{th:.4f}` | "
                f"{ev['auto_count']:,} | {ev['human_review_count']:,} | "
                f"{_fmt_pct(ev['coverage'])} | {_fmt_pct(ev['auto_accuracy'])} |"
            )

    lines.extend(
        [
            "",
            "## 4. Near-Empty OCR Documents (`char_count < 20`)",
            "",
            f"Held-out test set contains **{ne['total_near_empty_test_docs']}** near-empty OCR documents. "
            "Model A forces 100% of near-empty documents to human review; Models B and C evaluate them using visual/combined confidence.",
            "",
            "| Model | Threshold Target | Auto-Routed | Sent to Review | Near-Empty Coverage | Near-Empty Auto Accuracy | Overall Subset Accuracy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for t_key, t_lbl in (("by_model_at_95_threshold", "95%"), ("by_model_at_98_threshold", "98%")):
        for key in ("model_a_text", "model_b_image", "model_c_fusion"):
            st = ne[t_key][key]
            lines.append(
                f"| {MODEL_LABELS[key]} | {t_lbl} | {st['auto_count']:,} | {st['human_review_count']:,} | "
                f"{_fmt_pct(st['coverage'])} | {_fmt_pct(st['auto_accuracy'])} | {_fmt_pct(st['overall_subset_accuracy'])} |"
            )

    lines.extend(
        [
            "",
            "## 5. Per-Class Routing at the 98% Threshold (Model C on Test, n=50/class)",
            "",
            "| Class | Total | Auto-Routed | Human Review | Coverage | Auto Accuracy | Overall Class Accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(eval_data["per_class_at_98"], key=lambda r: r["coverage"]):
        lines.append(
            f"| `{row['label']}` | {row['total']} | {row['auto_count']} | {row['human_review_count']} | "
            f"{_fmt_pct(row['coverage'])} | {_fmt_pct(row['auto_accuracy'])} | {_fmt_pct(row['overall_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## 6. Charts",
            "",
            "![Coverage-Accuracy Curves](img/coverage_accuracy_curves.png)",
            "",
            "![Reliability Diagrams](img/reliability_diagram.png)",
            "",
            "![Per-Class Coverage at 98% Threshold](img/per_class_coverage_98.png)",
            "",
            "![Confusion Matrix Model C Test](img/confusion_matrix_combined_test.png)",
            "",
            "## 7. Artifacts & Runtimes",
            "",
            f"- **Embedding cache (`data/embeddings/resnet18.parquet`)**: `{train_data['embedding_cache']['cache_bytes']:,}` bytes (`{train_data['embedding_cache']['wall_seconds']:.2f}s`)",
            f"- **Saved models (`models/`)**: `model_a_text.joblib` (`{sizes['model_a_text.joblib']:,}` B), `model_b_image.joblib` (`{sizes['model_b_image.joblib']:,}` B), `model_c_fusion.joblib` (`{sizes['model_c_fusion.joblib']:,}` B)",
            f"- **Runtimes**: train/tune total `{rt['total_train']:.2f}s` (Model A `{rt['model_a_tuning_fit']:.2f}s`, Model B `{rt['model_b_tuning_fit']:.2f}s`, Model C `{rt['model_c_fusion_search']:.2f}s`), test evaluation `{eval_data['eval_seconds']:.2f}s`",
            "",
        ]
    )

    markdown = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".md.tmp")
    tmp_path.write_text(markdown, encoding="utf-8")
    os.replace(tmp_path, output_path)
    return markdown
