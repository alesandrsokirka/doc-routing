---
title: Document Classification & Confidence Routing
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Multimodal document classification with calibrated routing to human review
---

# Document Classification & Confidence Routing Demo

Interactive demo for [**doc-routing**](https://github.com/alesandrsokirka/doc-routing) — a 16-class document classification and confidence-based human-review routing pipeline trained on a 4,000-document stratified subset of RVL-CDIP.

Trained on 1990s scanned business documents (RVL-CDIP). Modern layouts may be routed to human review — that's the routing working as intended.

## Pipeline Overview

1. **Tesseract OCR** extracts text, character count, and word-level mean confidence.
2. **Model A (Text + OCR Meta)** scores word/char TF-IDF features plus scaled OCR metadata via Logistic Regression.
3. **Model B (Image)** embeds the document page using a frozen CPU **ResNet-18** (`512`-d) and classifies via Logistic Regression.
4. **Model C (Late Fusion + Calibration)** blends raw Model A (`0.85`) and Model B (`0.15`) probabilities, applies one-vs-rest **Platt sigmoid calibration**, and compares top-1 confidence against validation-chosen thresholds (`95%` or `98%` precision policy).
5. **Near-empty fallback (`char_count < 20`)**: documents with almost no OCR text bypass text-only routing and use **Model B's own calibrator and thresholds**.

## Privacy

Uploaded files are processed in memory for inference only and are not stored or logged.
