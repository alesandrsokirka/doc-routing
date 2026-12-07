# Document Routing Evaluation Results

- **Generated at (UTC)**: `2026-12-07T23:03:36.997121+00:00`
- **Splits**: `train=2,560`, `val=640`, `test=800` (`seed=42`, zero `doc_id` overlap)
- **Chosen hyperparameters (selected on `val`)**: Model A `C=5.0`, Model B `C=0.01`, Model C `text_weight=0.85` (`near_empty_fallback_to_image=True`)
- **Calibration**: `sigmoid` (Platt scaling fitted on `val`)

## 1. Classification & Calibration Metrics (Held-Out Test Set, n=800)

| Model | Stage | Accuracy | Macro-F1 | Brier Score | ECE (15 bins) | Log-Loss |
|---|---|---:|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | Before calibration | 73.50% | 0.7420 | 0.4361 | 0.2002 | 1.0903 |
| Model A (Text + OCR Meta) | After calibration | 73.50% | 0.7376 | 0.3878 | 0.0760 | 1.0022 |
| Model B (ResNet-18 Image) | Before calibration | 58.25% | 0.5757 | 0.5722 | 0.0799 | 1.4590 |
| Model B (ResNet-18 Image) | After calibration | 57.38% | 0.5655 | 0.5694 | 0.0465 | 1.4616 |
| Model C (Late Fusion) | Before calibration | 77.62% | 0.7783 | 0.4077 | 0.2504 | 1.0150 |
| Model C (Late Fusion) | After calibration | 78.38% | 0.7836 | 0.3282 | 0.0829 | 0.8541 |

### Calibration Method Selection on Validation (5-fold OOF)

| Model | Uncalibrated Brier / ECE | OOF Sigmoid Brier / ECE | OOF Isotonic Brier / ECE |
|---|---:|---:|---:|
| Model A (Text + OCR Meta) | 0.4509 / 0.1825 | 0.4035 / 0.0627 | 0.4138 / 0.0506 |
| Model B (ResNet-18 Image) | 0.5710 / 0.0722 | 0.5685 / 0.0480 | 0.5724 / 0.0478 |
| Model C (Late Fusion) | 0.4173 / 0.2273 | 0.3463 / 0.0695 | 0.3538 / 0.0455 |

## 2. Confidence Signal Comparison on Validation (Model C)

| Confidence Signal | Target 95% Val Cov / Acc (t) | Target 98% Val Cov / Acc (t) |
|---|---:|---:|
| Calibrated Top-1 Probability | 38.75% / 95.16% (`t=0.8462`) | 23.91% / 98.04% (`t=0.9239`) |
| Top-1 minus Top-2 Margin | 37.03% / 95.36% (`t=0.7844`) | 24.06% / 98.05% (`t=0.8882`) |

## 3. Routing Evaluation on Held-Out Test Set (Thresholds Frozen from Validation)

| Model | Target | Val Threshold | Test Auto-Routed | Test Human Review | Test Coverage | Test Auto Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | 95% | `0.7880` | 292 | 508 | 36.50% | 97.60% |
| Model A (Text + OCR Meta) | 98% | `0.9015` | 197 | 603 | 24.62% | 100.00% |
| Model B (ResNet-18 Image) | 95% | `0.9611` | 57 | 743 | 7.12% | 96.49% |
| Model B (ResNet-18 Image) | 98% | `0.9773` | 41 | 759 | 5.12% | 95.12% |
| Model C (Late Fusion) | 95% | `0.8462` | 284 | 516 | 35.50% | 97.54% |
| Model C (Late Fusion) | 98% | `0.9239` | 191 | 609 | 23.88% | 98.95% |

## 4. Near-Empty OCR Documents (`char_count < 20`)

Held-out test set contains **47** near-empty OCR documents. Model A forces 100% of near-empty documents to human review; Models B and C evaluate them using visual/combined confidence.

| Model | Threshold Target | Auto-Routed | Sent to Review | Near-Empty Coverage | Near-Empty Auto Accuracy | Overall Subset Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Model A (Text + OCR Meta) | 95% | 0 | 47 | 0.00% | N/A | 40.43% |
| Model B (ResNet-18 Image) | 95% | 10 | 37 | 21.28% | 100.00% | 70.21% |
| Model C (Late Fusion) | 95% | 24 | 23 | 51.06% | 83.33% | 70.21% |
| Model A (Text + OCR Meta) | 98% | 0 | 47 | 0.00% | N/A | 40.43% |
| Model B (ResNet-18 Image) | 98% | 8 | 39 | 17.02% | 100.00% | 70.21% |
| Model C (Late Fusion) | 98% | 19 | 28 | 40.43% | 89.47% | 70.21% |

## 5. Per-Class Routing at the 98% Threshold (Model C on Test, n=50/class)

| Class | Total | Auto-Routed | Human Review | Coverage | Auto Accuracy | Overall Class Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `memo` | 50 | 2 | 48 | 4.00% | 100.00% | 62.00% |
| `presentation` | 50 | 2 | 48 | 4.00% | 50.00% | 70.00% |
| `handwritten` | 50 | 4 | 46 | 8.00% | 100.00% | 82.00% |
| `scientific_report` | 50 | 4 | 46 | 8.00% | 100.00% | 74.00% |
| `budget` | 50 | 5 | 45 | 10.00% | 100.00% | 62.00% |
| `invoice` | 50 | 5 | 45 | 10.00% | 80.00% | 76.00% |
| `news_article` | 50 | 5 | 45 | 10.00% | 100.00% | 66.00% |
| `form` | 50 | 6 | 44 | 12.00% | 100.00% | 78.00% |
| `letter` | 50 | 7 | 43 | 14.00% | 100.00% | 68.00% |
| `file_folder` | 50 | 10 | 40 | 20.00% | 100.00% | 82.00% |
| `advertisement` | 50 | 11 | 39 | 22.00% | 100.00% | 88.00% |
| `questionnaire` | 50 | 19 | 31 | 38.00% | 100.00% | 78.00% |
| `scientific_publication` | 50 | 20 | 30 | 40.00% | 100.00% | 86.00% |
| `email` | 50 | 29 | 21 | 58.00% | 100.00% | 100.00% |
| `specification` | 50 | 29 | 21 | 58.00% | 100.00% | 88.00% |
| `resume` | 50 | 33 | 17 | 66.00% | 100.00% | 94.00% |

## 6. Charts

![Coverage-Accuracy Curves](img/coverage_accuracy_curves.png)

![Reliability Diagrams](img/reliability_diagram.png)

![Per-Class Coverage at 98% Threshold](img/per_class_coverage_98.png)

![Confusion Matrix Model C Test](img/confusion_matrix_combined_test.png)

## 7. Artifacts & Runtimes

- **Embedding cache (`data/embeddings/resnet18.parquet`)**: `9,024,330` bytes (`43.30s`)
- **Saved models (`models/`)**: `model_a_text.joblib` (`9,143,559` B), `model_b_image.joblib` (`44,167` B), `model_c_fusion.joblib` (`1,682` B)
- **Runtimes**: train/tune total `102.94s` (Model A `55.66s`, Model B `2.42s`, Model C `0.08s`), test evaluation `1.00s`
