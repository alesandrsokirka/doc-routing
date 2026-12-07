# Evaluation Methodology

## Data Splits and Leakage Prevention

The RVL-CDIP subset contains `4,000` documents (`200` train and `50` test per class across 16 classes) drawn from the dataset's own official `train` and `test` partitions. To prevent test leakage while tuning hyperparameters, calibration, fusion weights, and routing thresholds:

- **`train` (`2,560` docs, `160` per class)**: 80% stratified slice of the official train pool (`seed=42`). Used strictly to fit the TF-IDF vocabulary, feature scalers, and Logistic Regression classifiers (Models A and B).
- **`val` (`640` docs, `40` per class)**: Remaining 20% stratified slice of the official train pool (`seed=42`). Used for all design decisions:
  - Regularization hyperparameter selection (`C`) for Models A and B
  - Late-fusion weight `w` selection for Model C
  - Calibration method selection (`sigmoid` vs `isotonic`) evaluated via 5-fold stratified out-of-fold (OOF) validation predictions
  - Confidence signal comparison (`top1` probability vs `top1 - top2` margin)
  - Confidence threshold selection targeting `95%` and `98%` auto-routing accuracy
- **`test` (`800` docs, `50` per class)**: Official RVL-CDIP test split, untouched during training and threshold selection and evaluated once in `python -m docrouting evaluate`.

Disjointness across `train`, `val`, and `test` `doc_id`s is verified programmatically in `splits.py` and in `tests/test_splits.py`.

## Models

- **Model A (Text + OCR Meta)**: Union of word n-grams (`1..2`), character n-grams (`char_wb`, `3..5`), and scaled OCR quality metadata (`log1p(char_count)`, `ocr_mean_confidence / 100.0`, `is_near_empty`) -> multinomial Logistic Regression.
- **Model B (Image)**: Frozen pretrained `torchvision` ResNet-18 512-d global pooled embeddings (cached in `data/embeddings/resnet18.parquet` keyed by `(doc_id, sha256)`) -> `StandardScaler` -> multinomial Logistic Regression.
- **Model C (Combined Late Fusion)**: Convex combination `P_C = w * P_A + (1 - w) * P_B` over base probabilities (with `w` chosen on `val`), plus an optional fallback to pure image probabilities (`w = 0`) on near-empty OCR documents (`char_count < 20`) if it improves validation log-loss.

## Probability Calibration

With `640` validation documents (`40` per class), non-parametric isotonic regression has higher variance in tail probability bins than parametric sigmoid (Platt) scaling. Both methods are compared on `val` using 5-fold stratified out-of-fold Brier score and Expected Calibration Error (ECE, 15 bins) before fitting the final deployment calibrators on full `val`.

## Confidence-Based Routing Rules

1. **Confidence signals**: `top1 = max_k P(y=k|x)` and `margin = top1 - second_best`. Both are compared on `val` via coverage at 95%/98% target accuracy and area under the coverage-accuracy curve.
2. **Threshold selection**: For each target accuracy (`0.95`, `0.98`), choose the lowest threshold on OOF-calibrated `val` predictions whose auto-routed subset (`confidence >= t`, minimum 20 docs) achieves `>= target_accuracy`.
3. **Near-empty OCR policy**: Documents with `< 20` extracted characters (`is_near_empty = True`) are never auto-routed by Model A (text-only), so they always route to human review under Model A. Models B and C remain eligible to auto-route them when visual/combined confidence exceeds the threshold.
