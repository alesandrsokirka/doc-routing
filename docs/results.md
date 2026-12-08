# Document Routing Evaluation Results

- **Generated at (UTC)**: `2026-12-08T17:04:42.058496+00:00`
- **Splits**: `train=2,560`, `val=640`, `test=800` (`seed=42`, zero `doc_id` overlap)
- **Hyperparameters (selected on `val`)**: Model A `C=5.0`, Model B `C=0.01`, Model C `text_weight=0.85` (near-empty policy: `model_b_calibrator_and_threshold`)
- **Uncertainty intervals**: 95% Wilson intervals for auto-routed accuracy; 95% percentile bootstrap (`1,000` resamples, `seed=42`) for coverage, overall accuracy, and macro-F1.

## 1. Classification & Calibration Metrics (Held-Out Test Set, n=800)

| Model | Stage | Accuracy (95% CI) | Macro-F1 (95% CI) | Brier Score | ECE (15 bins) | Log-Loss |
|---|---|---:|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | Before calibration | 73.50% [70.5, 76.5] | 0.7420 [0.713, 0.769] | 0.4361 | 0.2002 | 1.0903 |
| Model A (Text + OCR Meta) | After calibration | 73.50% [70.5, 76.4] | 0.7376 [0.708, 0.765] | 0.3878 | 0.0760 | 1.0022 |
| Model B (ResNet-18 Image) | Before calibration | 58.25% [55.0, 61.6] | 0.5757 [0.540, 0.607] | 0.5722 | 0.0799 | 1.4590 |
| Model B (ResNet-18 Image) | After calibration | 57.38% [54.0, 60.9] | 0.5655 [0.531, 0.596] | 0.5694 | 0.0465 | 1.4616 |
| Model C (Late Fusion) | Before calibration | 77.62% [74.8, 80.8] | 0.7783 [0.748, 0.805] | 0.4077 | 0.2504 | 1.0150 |
| Model C (Late Fusion) | After calibration | 78.75% [76.0, 81.6] | 0.7876 [0.757, 0.814] | 0.3252 | 0.0750 | 0.8393 |

### Calibration Method Selection on Validation (5-fold OOF)

| Model | Uncalibrated Brier / ECE | OOF Sigmoid Brier / ECE | OOF Isotonic Brier / ECE |
|---|---:|---:|---:|
| Model A (Text + OCR Meta) | 0.4509 / 0.1825 | 0.4035 / 0.0627 | 0.4138 / 0.0506 |
| Model B (ResNet-18 Image) | 0.5710 / 0.0722 | 0.5685 / 0.0480 | 0.5724 / 0.0478 |
| Model C (Late Fusion) | 0.4173 / 0.2273 | 0.3445 / 0.0769 | 0.3522 / 0.0436 |

## 2. Confidence Signal Comparison on Validation (Model C)

| Confidence Signal | Target 95% Val Cov / Acc (t) | Target 98% Val Cov / Acc (t) |
|---|---:|---:|
| Calibrated Top-1 Probability | 41.25% / 95.08% (`t=0.7795`) | 20.16% / 98.45% (`t=0.9219`) |
| Top-1 minus Top-2 Margin | 38.75% / 95.16% (`t=0.7126`) | 19.84% / 98.43% (`t=0.8888`) |

## 3. Routing Evaluation on Held-Out Test Set (Thresholds Frozen from Validation)

| Model | Target | Val Threshold | Auto / Review | Test Coverage (95% CI) | Test Auto Accuracy (95% Wilson CI) |
|---|---|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | 95% | `0.7880` | 292 / 508 | 36.50% [33.2, 40.0] | 97.60% [95.1, 98.8] |
| Model A (Text + OCR Meta) | 98% | `0.9015` | 197 / 603 | 24.62% [21.8, 27.8] | 100.00% [98.1, 100.0] |
| Model B (ResNet-18 Image) | 95% | `0.9611` | 57 / 743 | 7.12% [5.4, 8.9] | 96.49% [88.1, 99.0] |
| Model B (ResNet-18 Image) | 98% | `0.9773` | 41 / 759 | 5.12% [3.7, 6.6] | 95.12% [83.9, 98.7] |
| Model C (Late Fusion) | 95% | `0.7795` (B `0.9611`) | 359 / 441 | 44.88% [41.6, 48.1] | 96.94% [94.6, 98.3] |
| Model C (Late Fusion) | 98% | `0.9219` (B `0.9773`) | 197 / 603 | 24.62% [21.6, 27.8] | 100.00% [98.1, 100.0] |

### Where Fusion Helps vs. Where It Doesn't

- **Where fusion helps**: Overall test accuracy rises from `73.50%` (Model A) and `57.38%` (Model B) to **`78.75%`** (Model C), Brier score improves from `0.3878` to **`0.3252`**, at the 95% target Model C lifts test coverage from `36.50%` to **`44.88%`** (`96.94%` acc), and on the `47` near-empty OCR documents Model C safely auto-routes `8` docs at the 98% policy (`100.00%`) where Model A forces all `47` to human review. In particular, Model C's 95%-target coverage rose from `35.5%` to `44.9%` after its Platt calibrator was fit on text-bearing validation docs only (with near-empty docs routed to Model B's calibrator and thresholds).
- **Where fusion does not help**: At the strict 98% operating point on text-bearing documents, Model A matches Model C cleanly (`24.62%` coverage at `100.00%` accuracy for Model A vs. `24.62%` coverage at `100.00%` accuracy for Model C, including `8` near-empty docs from Model B). Adding weaker visual logits (`57.38%` overall) does not expand the `>= 98%` precision text frontier beyond pure TF-IDF.

## 4. Near-Empty OCR Documents (`char_count < 20`)

Held-out test set contains **47** near-empty OCR documents. Model A blocks all near-empty docs (`0%` coverage). Model C routes near-empty docs exclusively via **Model B's own Platt calibrator and Model B's validation-chosen thresholds**.

| Model | Target | Auto / Review | Near-Empty Coverage (95% CI) | Near-Empty Auto Accuracy (95% Wilson CI) | Overall Subset Acc |
|---|---|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | 95% | 0 / 47 | 0.00% [0.0, 0.0] | N/A | 40.43% |
| Model B (ResNet-18 Image) | 95% | 10 / 37 | 21.28% [10.6, 34.0] | 100.00% [72.2, 100.0] | 70.21% |
| Model C (Late Fusion) | 95% | 10 / 37 | 21.28% [10.6, 34.0] | 100.00% [72.2, 100.0] | 70.21% |
| Model A (Text + OCR Meta) | 98% | 0 / 47 | 0.00% [0.0, 0.0] | N/A | 40.43% |
| Model B (ResNet-18 Image) | 98% | 8 / 39 | 17.02% [6.4, 29.8] | 100.00% [67.6, 100.0] | 70.21% |
| Model C (Late Fusion) | 98% | 8 / 39 | 17.02% [6.4, 29.8] | 100.00% [67.6, 100.0] | 70.21% |

## 5. Per-Class Routing at the 98% Threshold (Model C on Test, n=50/class)

| Class | Auto / Review | Coverage | Auto Accuracy (95% Wilson CI) | Overall Class Acc |
|---|---:|---:|---:|---:|
| `presentation` | 1 / 49 | 2.00% | 100.00% [20.7, 100.0] | 74.00% |
| `file_folder` | 4 / 46 | 8.00% | 100.00% [51.0, 100.0] | 80.00% |
| `handwritten` | 4 / 46 | 8.00% | 100.00% [51.0, 100.0] | 82.00% |
| `memo` | 4 / 46 | 8.00% | 100.00% [51.0, 100.0] | 62.00% |
| `news_article` | 4 / 46 | 8.00% | 100.00% [51.0, 100.0] | 68.00% |
| `budget` | 6 / 44 | 12.00% | 100.00% [61.0, 100.0] | 62.00% |
| `scientific_report` | 6 / 44 | 12.00% | 100.00% [61.0, 100.0] | 74.00% |
| `invoice` | 7 / 43 | 14.00% | 100.00% [64.6, 100.0] | 76.00% |
| `letter` | 7 / 43 | 14.00% | 100.00% [64.6, 100.0] | 68.00% |
| `form` | 8 / 42 | 16.00% | 100.00% [67.6, 100.0] | 78.00% |
| `advertisement` | 12 / 38 | 24.00% | 100.00% [75.8, 100.0] | 90.00% |
| `questionnaire` | 20 / 30 | 40.00% | 100.00% [83.9, 100.0] | 78.00% |
| `scientific_publication` | 20 / 30 | 40.00% | 100.00% [83.9, 100.0] | 86.00% |
| `email` | 29 / 21 | 58.00% | 100.00% [88.3, 100.0] | 100.00% |
| `specification` | 30 / 20 | 60.00% | 100.00% [88.6, 100.0] | 88.00% |
| `resume` | 35 / 15 | 70.00% | 100.00% [90.1, 100.0] | 94.00% |

## 6. Learning Curve (40, 80, and 160 Labeled Docs/Class)

Validation (`640` docs) and test (`800` docs) were held fixed. Ranges shown for `40` and `80` docs/class are **min–max across 3 seeds** (`42, 43, 44`), not confidence intervals; `160` docs/class uses the full training pool (`2,560` docs), so it has a single run (shown with 95% bootstrap/Wilson CIs).

| Train Docs / Class (Total) | Seeds | Model C Test Accuracy | Test Cov @ 95% Target (Auto Acc) | Test Cov @ 98% Target (Auto Acc) |
|---|---:|---:|---:|---:|
| 40 (640) | 3 | 71.83% [70.2–72.9 min–max] | 38.38% [31.0–43.0 min–max] (acc 96.78%) | 18.42% [10.6–23.0 min–max] (acc 98.87%) |
| 80 (1,280) | 3 | 75.33% [75.0–75.5 min–max] | 40.04% [35.8–45.2 min–max] (acc 96.67%) | 27.29% [24.5–30.5 min–max] (acc 98.70%) |
| 160 (2,560) | 1 | 78.75% [76.0, 81.6] | 44.88% [41.6, 48.1] (acc 96.94% [94.6, 98.3]) | 24.62% [21.6, 27.8] (acc 100.00% [98.1, 100.0]) |

![Learning Curve](img/learning_curve.png)

**Takeaway:** Overall test accuracy rises steadily with more labeled training documents (`71.8%` -> `75.3%` -> `78.8%`). However, thresholded coverage at the strict 98% precision target is noisy at this validation size (`n=640`), because discrete validation threshold jumps can trade several points of coverage for small changes in precision; accordingly, we make no per-step coverage-gain claims and no numeric extrapolation beyond the observed range.

## 7. Charts

![Coverage-Accuracy Curves](img/coverage_accuracy_curves.png)

![Reliability Diagrams](img/reliability_diagram.png)

![Per-Class Coverage at 98% Threshold](img/per_class_coverage_98.png)

![Confusion Matrix Model C Test](img/confusion_matrix_combined_test.png)

## 8. Artifacts & Runtimes

- **Embedding cache (`data/embeddings/resnet18.parquet`)**: `9,024,330` bytes (`0.16s`)
- **Saved models (`models/`)**: `model_a_text.joblib` (`9,143,557` B), `model_b_image.joblib` (`44,167` B), `model_c_fusion.joblib` (`1,682` B)
- **Runtimes**: train/tune total `51.52s` (Model A `48.92s`, Model B `1.20s`, Model C `0.03s`), test evaluation `4.17s`
