# Evaluation Methodology

## Data Splits and Leakage Prevention

The RVL-CDIP subset contains `4,000` documents (`200` train and `50` test per class across 16 classes) drawn from the dataset's official `train` and `test` partitions. To keep hyperparameter tuning, calibration, fusion weighting, and threshold selection completely separate from final test evaluation:

- **`train` (`2,560` docs, `160` per class)**: 80% stratified slice of the official train pool (`seed=42`). Used strictly to fit the TF-IDF vocabulary, feature scalers, and Logistic Regression classifiers (Models A and B).
- **`val` (`640` docs, `40` per class)**: Remaining 20% stratified slice of the official train pool (`seed=42`). Used for all model-selection and routing decisions:
  - Regularization parameter `C` for Models A and B
  - Late-fusion weight `w` for Model C on text-bearing documents
  - Calibration method selection (`sigmoid` vs `isotonic`) via 5-fold stratified out-of-fold (OOF) validation predictions
  - Confidence signal comparison (`top1` probability vs `top1 - top2` margin)
  - Confidence threshold selection targeting `95%` and `98%` auto-routing accuracy
- **`test` (`800` docs, `50` per class)**: Official RVL-CDIP test split, held out and evaluated once per final configuration.

Disjointness across `train`, `val`, and `test` `doc_id`s is enforced programmatically in `splits.py` and verified in `tests/test_splits.py`.

## Models and Calibration

- **Model A (Text + OCR Meta)**: Union of word n-grams (`1..2`), character n-grams (`char_wb`, `3..5`), and scaled OCR quality metadata (`log1p(char_count)`, `ocr_mean_confidence / 100.0`, `is_near_empty`) -> multinomial Logistic Regression.
- **Model B (Image)**: Frozen pretrained `torchvision` ResNet-18 512-d pooled embeddings (cached in `data/embeddings/resnet18.parquet` keyed by `(doc_id, sha256)`) -> `StandardScaler` -> multinomial Logistic Regression.
- **Model C (Late Fusion)**: Convex blend `P_C = w * P_A + (1 - w) * P_B` on text-bearing documents (`char_count >= 20`), with `w` chosen on `val`.

With `40` validation examples per class, parametric Platt scaling (`sigmoid`) is compared against non-parametric isotonic regression via 5-fold OOF validation Brier score and Expected Calibration Error (ECE, 15 equal-width bins), then fitted on full `val`.

## Per-Slice Confidence Routing & Confidence Intervals

1. **Confidence signals**: `top1 = max_k P(y=k|x)` and `margin = top1 - second_best` are compared on `val` for coverage at `95%` and `98%` target accuracy.
2. **Threshold selection**: For each target (`0.95`, `0.98`), choose the lowest threshold on OOF-calibrated `val` predictions whose auto-routed subset (`confidence >= t`, minimum 20 docs) achieves `>= target_accuracy`.
3. **Near-empty OCR policy (`char_count < 20`)**:
   - **Model A** never auto-routes near-empty OCR documents (`100%` sent to human review).
   - **Model C** routes near-empty documents exclusively through **Model B's own Platt calibrator and Model B's own validation-chosen thresholds** rather than Model C's text-slice calibrator and lower threshold, ensuring visual-only predictions are calibrated to their own reliability curve.
4. **Uncertainty quantification**: All test routing accuracies report **95% Wilson score confidence intervals**; test overall accuracy, macro-F1, and routing coverage report **95% percentile bootstrap intervals** (`1,000` resamples, `seed=42`).
