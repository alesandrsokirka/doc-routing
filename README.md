# doc-routing

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces%20(placeholder)-blue)](https://huggingface.co/spaces/alesandrsokirka/doc-routing-demo)

Multimodal document classification with calibrated confidence routing to human review on a 4,000-document RVL-CDIP subset.

## Live Demo

- **Hugging Face Space:** [https://huggingface.co/spaces/alesandrsokirka/doc-routing-demo](https://huggingface.co/spaces/alesandrsokirka/doc-routing-demo) *(placeholder URL — update after deploying `space/`)*
- **Run locally:** `python space/app.py` (see [space/README.md](space/README.md) for standalone Hugging Face Spaces packaging).

## Pipeline Architecture

```mermaid
flowchart LR
    A["Document Scan"] --> B["Tesseract OCR"]
    B --> C["Model A: TF-IDF + OCR Meta"]
    A --> D["Model B: ResNet-18 Image"]
    C --> E["Model C: Late Fusion"]
    D --> E
    E --> F["Platt Sigmoid Calibration"]
    B -->|"char_count < 20"| D
    D -->|"Model B Calibrator & Threshold"| G["Per-Slice Confidence Threshold"]
    F -->|"char_count >= 20"| G
    G -->|">= threshold"| H["Auto-Route"]
    G -->|"< threshold"| I["Human Review Queue"]
```

## Headline Results (Held-Out Test Set, n=800)

All hyperparameters, fusion weights (`text_weight=0.85`), Platt calibrators, and routing thresholds were selected on `val` (`640` docs) before touching `test` (`800` docs). Intervals are 95% Wilson bounds for auto-routed accuracy and 95% percentile bootstrap (`1,000` resamples, `seed=42`) for coverage, overall accuracy, and macro-F1.

| Model | Overall Acc (95% CI) | Macro-F1 (95% CI) | ECE | 95% Target: Cov / Auto Acc | 98% Target: Cov / Auto Acc |
|---|---:|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | 73.50% [70.5, 76.4] | 0.7376 [0.708, 0.765] | 0.0760 | 36.50% [33.2, 40.0] / 97.60% [95.1, 98.8] | 24.62% [21.8, 27.8] / 100.00% [98.1, 100.0] |
| Model B (ResNet-18 Image) | 57.38% [54.0, 60.9] | 0.5655 [0.531, 0.596] | 0.0465 | 7.12% [5.4, 8.9] / 96.49% [88.1, 99.0] | 5.12% [3.7, 6.6] / 95.12% [83.9, 98.7] |
| Model C (Late Fusion) | **78.75% [76.0, 81.6]** | **0.7876 [0.757, 0.814]** | 0.0750 | **44.88% [41.6, 48.1]** / 96.94% [94.6, 98.3] | **24.62% [21.6, 27.8]** / **100.00% [98.1, 100.0]** |

On the `47` near-empty OCR test documents (`char_count < 20`), Model A blocks all `47` (`0%` coverage), whereas Model C delegates them to Model B's own calibrator and thresholds, auto-routing `10/47` (`21.28%`, `100.00%` [72.2, 100.0] acc) at the 95% target and `8/47` (`17.02%`, `100.00%` [67.6, 100.0] acc) at the 98% target.

![Coverage vs. Auto-Routed Accuracy](docs/img/coverage_accuracy_curves.png)

![Learning Curve](docs/img/learning_curve.png)

Full tables, per-class breakdowns, reliability diagrams, and confusion matrix are in [docs/results.md](docs/results.md).

## Out-of-Distribution Check (Modern Documents)

About 200 labeled modern documents (~17 per class) recovered automation from 30% to 79% at the 95% target without retraining the models — only the confidence calibration was refit.

Evaluating the **frozen** pipeline (no retraining, no threshold tuning) on **RVL-CDIP-N** ([Larson et al., NeurIPS 2022 Datasets & Benchmarks](https://arxiv.org/abs/2210.07448); HF mirror [`jordyvl/RVL-CDIP-N`](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N), **CC BY 3.0** license, no files redistributed): `1,002` modern public documents across `12` of the `16` classes. OOD Macro-F1 is averaged strictly over the `12` present classes (predictions into the `4` absent classes still count as errors against the true class).

| Split (Model C Late Fusion) | Overall Acc (95% CI) | Macro-F1 (95% CI) | ECE | Near-Empty Share | @95% Target: Cov / Auto Acc | @98% Target: Cov / Auto Acc |
|---|---:|---:|---:|---:|---:|---:|
| In-Dist (`test`, n=800, 16 classes) | 78.75% [76.0, 81.6] | 0.7876 [0.757, 0.814] | 0.0750 | 5.88% (`47/800`) | 44.88% [41.6, 48.1] / 96.94% [94.6, 98.3] | 24.62% [21.6, 27.8] / 100.00% [98.1, 100.0] |
| OOD (`RVL-CDIP-N`, n=1,002, 12 classes) | 84.33% [82.0, 86.4] | 0.8424 [0.815, 0.866] | 0.1969 | 3.09% (`31/1,002`) | 30.24% [27.5, 33.1] / **99.34%** [97.6, 99.8] | 7.19% [5.7, 8.9] / **100.00%** [94.9, 100.0] |

![In-Distribution vs Out-of-Distribution Coverage-Accuracy](docs/img/ood_coverage_accuracy.png)

Routing responds conservatively under shift for Model C: modern OCR lifts TF-IDF Model A (`73.50%` -> `80.94%`), whereas modern visual layouts drop ResNet-18 Model B (`57.38%` -> `49.90%`), lowering calibrated confidence (`ECE` `0.0750` -> `0.1969`) and cutting auto-processed coverage from `44.88%` to `30.24%` (`@95%`, only `2` silent failures: `1` `form` -> `questionnaire`, `1` `news_article` -> `handwritten`) and `24.62%` to `7.19%` (`@98%`, `0` silent failures). None of the `55` predictions into the `4` absent classes auto-routed, while **Model B alone fails silently at `@95%`** (coverage flat `7.12%` -> `6.99%`, auto-accuracy falling to `92.86%`).

### Recalibrating on Modern Documents (Models A/B Frozen)

Splitting RVL-CDIP-N 50/50 stratified (`ood-calib=501`, `ood-test=501`, `seed=42`) and refitting **only** Platt calibrators + thresholds (`50`/`100`/`200` ranges are **min–max across 3 seeds**; `0`/`501` show **95% CIs**):

| Labeled Modern Docs | ECE | @95% Cov / Auto Acc (`ood-test`, n=501) | @98% Cov / Auto Acc (`ood-test`, n=501) |
|---|---:|---:|---:|
| `0 (frozen)` *(baseline)* | 0.2010 | 29.54% [25.7, 33.5] / 99.32% [96.3, 99.9] | 8.58% [6.2, 11.0] / 100.00% [91.8, 100.0] |
| `50` *(3 seeds)* | 0.0656 | 81.97% [76.6–89.0] / 90.12% [88.1–92.2] | 56.89% [38.7–75.2] / 96.04% [92.3–99.0] |
| `100` *(3 seeds)* | 0.0753 | 74.05% [69.7–76.6] / 95.15% [94.7–95.4] | 50.77% [23.4–68.5] / 97.36% [95.9–99.1] |
| `200` *(3 seeds)* | 0.0967 | 79.17% [78.6–79.8] / **95.04%** [94.8–95.4] | 46.04% [40.7–51.3] / **99.16%** [98.8–99.5] |
| `501 (all)` *(1 run)* | 0.1015 | 78.44% [74.8, 82.0] / **95.42%** [92.9, 97.1] | **59.08%** [54.9, 63.3] / **98.99%** [97.1, 99.7] |

![OOD Recalibration](docs/img/ood_recalibration.png)

At `50` modern labels, threshold estimation overshoots coverage and violates both precision targets; by **`200` labeled modern docs** (~17/class), auto-accuracy stays at or within 0.2 pp of the 95% target (`79.17%` cov, `94.8–95.4%` acc) and above the 98% target (`46.04%` cov, `98.8–99.5%` acc) across all 3 seeds (`501` docs lifts `@98%` to `59.08%` at `98.99%` accuracy). Full tables and per-class breakdown in [docs/results.md](docs/results.md#7-out-of-distribution-check-modern-documents).

## Why 78.75% Accuracy Is Not the Point

Published models trained on the full 320,000-image RVL-CDIP training set with GPUs reach `95.93%` (LayoutLMv3-large, Huang et al., [arXiv:2204.08387](https://arxiv.org/abs/2204.08387)) and `92.69%` for image-only transformers (DiT-large, Li et al., [arXiv:2203.02378](https://arxiv.org/abs/2203.02378)). The goal is honest confidence and routing under a small labeling budget on CPU, not maximum accuracy.

## Key Design Decisions

- **Validation-only tuning and thresholds**: The `3,200`-document train pool is split 80/20 into `train` (`2,560`) and `val` (`640`). Regularization (`C`), fusion weight, Platt calibration, and routing thresholds are all chosen on `val` before a single pass on `test` (`800`). See [docs/method.md](docs/method.md).
- **Sigmoid (Platt) calibration over isotonic**: With only `40` validation docs per class, 5-fold out-of-fold validation showed lower Brier scores for sigmoid scaling across every model (`0.4035` vs `0.4138` for A, `0.5685` vs `0.5724` for B, `0.3445` vs `0.3522` for C).
- **Per-slice routing for near-empty OCR**: Documents with `< 20` OCR characters never auto-route on text alone and are evaluated using Model B's own calibrator and thresholds (`t=0.9611` / `0.9773`), avoiding miscalibration from applying text-slice thresholds to visual-only predictions.
- **Top-1 probability over top-1 minus top-2 margin**: On validation, calibrated top-1 probability yielded higher coverage at both targets (`41.25%` vs `38.75%` at 95%; `20.16%` vs `19.84%` at 98%) and maps directly to reliability diagrams.

## Limitations & Next Steps

- **Training scale**: Moving from `40` to `80` to `160` docs/class lifts overall accuracy (`71.8% -> 75.3% -> 78.8%`) with tapering returns on frozen features; larger gains require richer representations rather than just more linear-head labels.
- **Layout-blind features**: Bag-of-n-grams TF-IDF and global ResNet-18 pooling discard 2D spatial layout; replacing them with a layout-aware document model (e.g., LayoutLMv3) is the clearest accuracy upgrade.
- **Tiered routing**: Adding a multimodal LLM classifier tier for the `~55%`–`75%` of documents rejected by the linear gate would cut human review volume before final escalation.

## Data Source & Terms

- **In-distribution (`RVL-CDIP`):** A 4,000-document stratified subset of **RVL-CDIP** (Harley et al., ICDAR 2015), derived from IIT-CDIP and the UCSF Industry Documents Library under research/non-commercial copyright terms ([UCSF terms](https://www.industrydocuments.ucsf.edu/help/copyright/)), streamed from `chainyo/rvl-cdip` on Hugging Face.
- **Out-of-distribution (`RVL-CDIP-N`):** `1,002` modern public documents from **RVL-CDIP-N** ([Larson et al., NeurIPS 2022 Datasets & Benchmarks](https://arxiv.org/abs/2210.07448); author repo [`gxlarson/rvl-cdip-ood`](https://github.com/gxlarson/rvl-cdip-ood); Hugging Face mirror [`jordyvl/RVL-CDIP-N`](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N)), licensed under **CC BY 3.0**.
- **No dataset images, OCR caches, embeddings, or trained model binaries are redistributed in this repository.**

## Reproduce Locally

Prerequisites: Python `3.11+` and [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (`winget install --id UB-Mannheim.TesseractOCR` on Windows).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\pip install --no-deps -e .

.venv\Scripts\python -m docrouting fetch
.venv\Scripts\python -m docrouting ocr --workers 16
.venv\Scripts\python -m docrouting profile
.venv\Scripts\python -m docrouting train
.venv\Scripts\python -m docrouting evaluate
.venv\Scripts\python -m docrouting learning-curve
.venv\Scripts\python -m docrouting report

# Lint & offline unit tests
.venv\Scripts\ruff check src tests
.venv\Scripts\pytest -v
```

Code is licensed under [MIT](LICENSE).
