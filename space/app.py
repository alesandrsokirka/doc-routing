"""Gradio demo for calibrated multimodal document classification and routing."""

from __future__ import annotations

import io
import os
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
import pypdfium2 as pdfium
import pytesseract
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

SPACE_DIR = Path(__file__).resolve().parent
if str(SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SPACE_DIR))

from docrouting.models import (  # noqa: E402
    ImageModelWrapper,
    LateFusionModel,
    MulticlassProbCalibrator,
    TextModelWrapper,
    TextSample,
)

GITHUB_REPO_URL = "https://github.com/alesandrsokirka/doc-routing"
NEAR_EMPTY_CHAR_THRESHOLD = 20
OCR_PREVIEW_LIMIT = 500

POLICY_CHOICES = {
    "95% accuracy target": "target_95",
    "98% accuracy target": "target_98",
}


def resolve_models_dir() -> Path:
    """Locate trained joblib bundles in space/models or parent models/."""
    local_models = SPACE_DIR / "models"
    if (local_models / "model_c_fusion.joblib").exists():
        return local_models
    parent_models = SPACE_DIR.parent / "models"
    if (parent_models / "model_c_fusion.joblib").exists():
        return parent_models
    raise FileNotFoundError(
        "Trained model bundles not found. Expected model_a_text.joblib, "
        "model_b_image.joblib, and model_c_fusion.joblib in space/models/."
    )


def resolve_tesseract_cmd() -> str | None:
    """Locate Tesseract OCR binary from env, PATH, or standard Windows locations."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        return env_cmd
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    for candidate in (
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
    ):
        if candidate.exists():
            return str(candidate)
    return None


def parse_tesseract_data(data: dict[str, list[Any]]) -> tuple[str, int, float | None]:
    """Reconstruct line-broken text, word count, and mean confidence from image_to_data."""
    texts = data.get("text", [])
    confs = data.get("conf", [])
    blocks = data.get("block_num", [])
    pars = data.get("par_num", [])
    lines = data.get("line_num", [])

    line_tokens: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    line_order: list[tuple[int, int, int]] = []
    valid_confs: list[float] = []
    word_count = 0

    for idx, raw_word in enumerate(texts):
        word = str(raw_word).strip() if raw_word is not None else ""
        if not word:
            continue
        word_count += 1

        line_key = (
            int(blocks[idx]) if idx < len(blocks) else 0,
            int(pars[idx]) if idx < len(pars) else 0,
            int(lines[idx]) if idx < len(lines) else idx,
        )
        if line_key not in line_tokens:
            line_order.append(line_key)
        line_tokens[line_key].append(word)

        if idx < len(confs):
            try:
                conf_val = float(confs[idx])
                if conf_val >= 0.0:
                    valid_confs.append(conf_val)
            except (TypeError, ValueError):
                pass

    extracted_text = "\n".join(" ".join(line_tokens[key]) for key in line_order).strip()
    mean_conf = round(sum(valid_confs) / len(valid_confs), 4) if valid_confs else None
    return extracted_text, word_count, mean_conf


def load_document_in_memory(file_path: str) -> tuple[Image.Image, str]:
    """Read an uploaded image or single-page PDF into an RGB PIL Image in memory."""
    path = Path(file_path)
    raw_bytes = path.read_bytes()
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        pdf = pdfium.PdfDocument(raw_bytes)
        try:
            page_count = len(pdf)
            if page_count == 0:
                raise ValueError("Uploaded PDF has no pages.")
            page = pdf[0]
            try:
                bitmap = page.render(scale=200.0 / 72.0)
                pil_img = bitmap.to_pil().convert("RGB")
            finally:
                page.close()
        finally:
            pdf.close()
        note = "PDF page 1 of 1" if page_count == 1 else f"PDF has {page_count} pages; processed page 1 only"
        return pil_img, note

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
    return rgb, f"Image ({rgb.width}x{rgb.height})"


def extract_ocr_from_image(img: Image.Image, tesseract_cmd: str | None) -> dict[str, Any]:
    """Run Tesseract OCR on an in-memory PIL image."""
    os.environ["OMP_THREAD_LIMIT"] = "1"
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    gray_or_rgb = img.convert("L")
    t0 = time.perf_counter()
    data = pytesseract.image_to_data(
        gray_or_rgb,
        output_type=pytesseract.Output.DICT,
        config="--oem 1 --psm 3",
    )
    ocr_ms = (time.perf_counter() - t0) * 1000.0

    text, word_count, mean_conf = parse_tesseract_data(data)
    char_count = len(text)
    is_near_empty = char_count < NEAR_EMPTY_CHAR_THRESHOLD
    return {
        "text": text,
        "char_count": char_count,
        "word_count": word_count,
        "mean_conf": mean_conf,
        "is_near_empty": is_near_empty,
        "ocr_ms": ocr_ms,
    }


@dataclass
class PredictionResult:
    """Structured inference and routing output for one document."""

    predicted_class: str
    confidence: float
    decision: str
    policy_label: str
    policy_key: str
    active_threshold: float
    near_empty_applied: bool
    top3: dict[str, float]
    model_a_top1: tuple[str, float]
    model_b_top1: tuple[str, float]
    model_c_text_top1: tuple[str, float]
    ocr_char_count: int
    ocr_word_count: int
    ocr_mean_conf: float | None
    ocr_preview: str
    source_note: str
    ocr_ms: float
    resnet_ms: float
    models_ms: float
    total_ms: float
    preview_image: Image.Image


class RouterEngine:
    """Singleton CPU inference engine loading joblib artifacts and ResNet-18."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or resolve_models_dir()
        self.tesseract_cmd = resolve_tesseract_cmd()

        bundle_a = joblib.load(self.models_dir / "model_a_text.joblib")
        bundle_b = joblib.load(self.models_dir / "model_b_image.joblib")
        bundle_c = joblib.load(self.models_dir / "model_c_fusion.joblib")

        self.model_a: TextModelWrapper = bundle_a["model"]
        self.cal_a: MulticlassProbCalibrator = bundle_a["calibrator"]
        self.model_b: ImageModelWrapper = bundle_b["model"]
        self.cal_b: MulticlassProbCalibrator = bundle_b["calibrator"]
        self.fusion: LateFusionModel = bundle_c["fusion"]
        self.cal_c: MulticlassProbCalibrator = bundle_c["calibrator"]
        self.thresholds: dict[str, dict[str, Any]] = bundle_c["thresholds"]
        self.classes: tuple[str, ...] = tuple(bundle_c["classes"])

        torch.set_num_threads(min(4, os.cpu_count() or 2))
        weights = ResNet18_Weights.DEFAULT
        self.preprocess = weights.transforms()
        backbone = resnet18(weights=weights)
        backbone.fc = nn.Identity()
        backbone.eval()
        self.backbone = backbone

    def _embed_image(self, img: Image.Image) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        tensor = self.preprocess(img).unsqueeze(0)
        with torch.no_grad():
            feats = self.backbone(tensor).cpu().numpy().astype(np.float32)
        resnet_ms = (time.perf_counter() - t0) * 1000.0
        return feats, resnet_ms

    def predict(self, file_path: str, policy_label: str = "95% accuracy target") -> PredictionResult:
        """Run OCR, ResNet-18 embedding, Models A/B/C, calibration, and routing."""
        t_total = time.perf_counter()
        if policy_label not in POLICY_CHOICES:
            raise ValueError(f"Unsupported policy: {policy_label}")
        policy_key = POLICY_CHOICES[policy_label]

        img, source_note = load_document_in_memory(file_path)
        ocr_info = extract_ocr_from_image(img, self.tesseract_cmd)
        embedding, resnet_ms = self._embed_image(img)

        t_models = time.perf_counter()
        is_ne = bool(ocr_info["is_near_empty"])
        mean_conf = ocr_info["mean_conf"]
        sample = TextSample(
            texts=[ocr_info["text"]],
            char_counts=np.array([ocr_info["char_count"]], dtype=np.int64),
            ocr_confidences=np.array(
                [np.nan if mean_conf is None else float(mean_conf)],
                dtype=np.float64,
            ),
            is_near_empty=np.array([is_ne], dtype=bool),
        )

        raw_a = self.model_a.predict_proba(sample)
        raw_b = self.model_b.predict_proba(embedding)
        raw_c = self.fusion.predict_proba(raw_a, raw_b, is_near_empty=np.array([is_ne], dtype=bool))

        cal_a_probs = self.cal_a.predict_proba(raw_a)[0]
        cal_b_probs = self.cal_b.predict_proba(raw_b)[0]
        cal_c_text_probs = self.cal_c.predict_proba(raw_c)[0]

        if is_ne:
            effective_probs = cal_b_probs
            active_threshold = float(self.thresholds["model_b_image"][policy_key]["threshold"])
        else:
            effective_probs = cal_c_text_probs
            active_threshold = float(self.thresholds["model_c_fusion"][policy_key]["threshold"])
        models_ms = (time.perf_counter() - t_models) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        pred_idx = int(np.argmax(effective_probs))
        pred_class = self.classes[pred_idx]
        confidence = float(effective_probs[pred_idx])
        decision = "AUTO-PROCESS" if confidence >= active_threshold else "HUMAN REVIEW"

        top3_indices = np.argsort(effective_probs)[::-1][:3]
        top3 = {self.classes[int(i)]: float(effective_probs[int(i)]) for i in top3_indices}

        idx_a = int(np.argmax(cal_a_probs))
        idx_b = int(np.argmax(cal_b_probs))
        idx_c = int(np.argmax(cal_c_text_probs))

        raw_text = ocr_info["text"]
        if not raw_text:
            preview = "(No OCR text extracted)"
        elif len(raw_text) > OCR_PREVIEW_LIMIT:
            preview = raw_text[:OCR_PREVIEW_LIMIT] + "..."
        else:
            preview = raw_text

        return PredictionResult(
            predicted_class=pred_class,
            confidence=confidence,
            decision=decision,
            policy_label=policy_label,
            policy_key=policy_key,
            active_threshold=active_threshold,
            near_empty_applied=is_ne,
            top3=top3,
            model_a_top1=(self.classes[idx_a], float(cal_a_probs[idx_a])),
            model_b_top1=(self.classes[idx_b], float(cal_b_probs[idx_b])),
            model_c_text_top1=(self.classes[idx_c], float(cal_c_text_probs[idx_c])),
            ocr_char_count=int(ocr_info["char_count"]),
            ocr_word_count=int(ocr_info["word_count"]),
            ocr_mean_conf=mean_conf,
            ocr_preview=preview,
            source_note=source_note,
            ocr_ms=round(ocr_info["ocr_ms"], 1),
            resnet_ms=round(resnet_ms, 1),
            models_ms=round(models_ms, 1),
            total_ms=round(total_ms, 1),
            preview_image=img,
        )


_ENGINE: RouterEngine | None = None


def get_engine() -> RouterEngine:
    """Return cached RouterEngine instance, initializing models on first use."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = RouterEngine()
    return _ENGINE


def _coerce_filepath(file_input: Any) -> str | None:
    if file_input is None:
        return None
    if isinstance(file_input, list):
        return _coerce_filepath(file_input[0]) if file_input else None
    if hasattr(file_input, "name"):
        return str(file_input.name)
    return str(file_input)


def classify_document(
    file_input: Any,
    policy_label: str,
) -> tuple[Image.Image | None, str, dict[str, float], str, str]:
    """Gradio callback formatting PredictionResult for the UI."""
    file_path = _coerce_filepath(file_input)
    if not file_path:
        return (
            None,
            "Upload a PNG, JPG, TIFF, or single-page PDF (or click a synthetic example below) and press **Route Document**.",
            {},
            "",
            "",
        )

    res = get_engine().predict(file_path, policy_label=policy_label)
    badge = "AUTO-PROCESS" if res.decision == "AUTO-PROCESS" else "HUMAN REVIEW"
    ne_text = (
        f"Yes (`char_count={res.ocr_char_count} < {NEAR_EMPTY_CHAR_THRESHOLD}` → routed via Model B's calibrator & threshold)"
        if res.near_empty_applied
        else f"No (`char_count={res.ocr_char_count} >= {NEAR_EMPTY_CHAR_THRESHOLD}` → routed via Model C fusion)"
    )

    decision_md = "\n".join(
        [
            f"### Routing Decision: **{badge}**",
            f"- **Predicted Class:** `{res.predicted_class}`",
            f"- **Calibrated Confidence:** `{res.confidence * 100.0:.2f}%` (threshold `{res.active_threshold:.4f}` for `{res.policy_label}`)",
            f"- **Near-Empty OCR Rule Applied:** {ne_text}",
            f"- **Input:** {res.source_note} | **Total CPU Latency:** `{res.total_ms:.1f} ms`",
        ]
    )

    mean_conf_str = f"{res.ocr_mean_conf:.1f}" if res.ocr_mean_conf is not None else "N/A"
    active_c_label = (
        f"`{res.model_b_top1[0]}` ({res.model_b_top1[1] * 100.0:.2f}% — fallback to B)"
        if res.near_empty_applied
        else f"`{res.model_c_text_top1[0]}` ({res.model_c_text_top1[1] * 100.0:.2f}%)"
    )

    details_md = "\n".join(
        [
            "| Stage | Predicted Class | Calibrated Top-1 Prob |",
            "|---|---|---:|",
            f"| Model A (TF-IDF + OCR Meta) | `{res.model_a_top1[0]}` | {res.model_a_top1[1] * 100.0:.2f}% |",
            f"| Model B (ResNet-18 Image) | `{res.model_b_top1[0]}` | {res.model_b_top1[1] * 100.0:.2f}% |",
            f"| Model C (Active Routed Prob) | {active_c_label.split(' (')[0]} | {res.confidence * 100.0:.2f}% |",
            "",
            f"**OCR Stats:** `{res.ocr_char_count}` chars, `{res.ocr_word_count}` words, mean word confidence `{mean_conf_str}` | "
            f"**Latency Breakdown:** OCR `{res.ocr_ms:.1f} ms`, ResNet-18 `{res.resnet_ms:.1f} ms`, Linear+Cal `{res.models_ms:.1f} ms`",
        ]
    )

    return res.preview_image, decision_md, res.top3, details_md, res.ocr_preview


def _example_rows() -> list[list[Any]]:
    examples_dir = SPACE_DIR / "examples"
    rows: list[list[Any]] = []
    for name, policy in (
        ("synthetic_invoice.png", "95% accuracy target"),
        ("synthetic_letter.png", "95% accuracy target"),
        ("synthetic_resume.png", "98% accuracy target"),
    ):
        candidate = examples_dir / name
        if candidate.exists():
            rows.append([str(candidate), policy])
    return rows


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="doc-routing — Document Classification & Confidence Routing") as demo:
        gr.Markdown(
            f"""
# Document Classification & Confidence Routing

Multimodal 16-class document classifier (**Tesseract OCR + TF-IDF** fused with **ResNet-18** visual embeddings) using **Platt sigmoid calibration** and validation-frozen confidence thresholds to route uncertain documents to human review.

**Privacy:** uploaded files are processed in memory for inference only and are not stored or logged.  
**Source & Benchmarks:** [GitHub — alesandrsokirka/doc-routing]({GITHUB_REPO_URL})
            """.strip()
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(
                    "Trained on 1990s scanned business documents (RVL-CDIP). "
                    "Modern layouts may be routed to human review — that's the routing working as intended."
                )
                file_input = gr.File(
                    label="Upload Document (PNG, JPG, TIFF, or single-page PDF)",
                    file_count="single",
                    file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"],
                    type="filepath",
                )
                policy_input = gr.Radio(
                    choices=list(POLICY_CHOICES.keys()),
                    value="95% accuracy target",
                    label="Routing Policy (Thresholds Frozen from Validation)",
                )
                run_btn = gr.Button("Route Document", variant="primary")

                examples = _example_rows()
                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[file_input, policy_input],
                        label="Synthetic Examples (Generated with PIL — Not RVL-CDIP Data)",
                    )

            with gr.Column(scale=1):
                decision_out = gr.Markdown(
                    value="Upload a document or select a synthetic example below to run calibrated routing."
                )
                top3_out = gr.Label(
                    num_top_classes=3,
                    label="Top-3 Predicted Classes (Calibrated Confidence)",
                )
                details_out = gr.Markdown()
                ocr_out = gr.Textbox(
                    label=f"OCR Text Preview (first ~{OCR_PREVIEW_LIMIT} chars)",
                    lines=8,
                    interactive=False,
                )
                preview_out = gr.Image(label="Processed Document Page", interactive=False, height=340)

        with gr.Accordion("How it works", open=False):
            gr.Markdown(
                f"""
- **Model A (Text + OCR Meta):** Word (1–2 gram) and character-wb (3–5 gram) TF-IDF features combined with standardized `log(char_count+1)`, mean OCR word confidence, and a near-empty flag (`char_count < 20`), classified with Logistic Regression (`C=5.0`).
- **Model B (Visual):** Frozen CPU `ResNet-18` (`512`-d global embeddings) classified with standardized Logistic Regression (`C=0.01`).
- **Model C (Late Fusion & Platt Calibration):** Blends Model A (`0.85`) and Model B (`0.15`) probabilities, then applies validation-fit one-vs-rest Platt sigmoid calibration (`78.75%` overall accuracy, `0.0750` ECE on held-out `test=800`).
- **Per-Slice Routing:**
  - Text-bearing documents (`char_count >= 20`) route using Model C's calibrated top-1 probability against frozen validation thresholds (`0.7795` for `95%` accuracy target; `0.9219` for `98%` accuracy target).
  - Near-empty OCR documents (`char_count < 20`) fall back exclusively to **Model B's own Platt calibrator and thresholds** (`0.9611` at `95%`, `0.9773` at `98%`).
- **Important Scope Note:** Trained on a `2,560`-doc subset of RVL-CDIP (`160` docs/class) with `640` validation docs on CPU; built to demonstrate honest confidence estimation and selective automation rather than frontier GPU accuracy.
- Repository: [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})
                """.strip()
            )

        run_btn.click(
            fn=classify_document,
            inputs=[file_input, policy_input],
            outputs=[preview_out, decision_out, top3_out, details_out, ocr_out],
        )

    return demo


# Initialize weights/models once at startup so the first UI request has no cold-load delay.
get_engine()

if __name__ == "__main__":
    app = build_demo()
    app.launch()
