"""Document classification models (text, image, late fusion) and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class TextSample:
    """Text + OCR quality metadata inputs for Model A."""

    texts: list[str]
    char_counts: np.ndarray
    ocr_confidences: np.ndarray
    is_near_empty: np.ndarray


def _build_meta_matrix(sample: TextSample) -> np.ndarray:
    log_chars = np.log1p(np.maximum(sample.char_counts, 0)).astype(np.float64)
    conf_norm = np.where(
        np.isnan(sample.ocr_confidences),
        0.0,
        sample.ocr_confidences / 100.0,
    ).astype(np.float64)
    near_empty = sample.is_near_empty.astype(np.float64)
    return np.column_stack([log_chars, conf_norm, near_empty])


class TextModelWrapper:
    """Model A: word + char TF-IDF plus scaled OCR meta features -> LogisticRegression."""

    def __init__(self, c_reg: float = 2.0, max_iter: int = 1000) -> None:
        self.c_reg = c_reg
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=30_000,
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=40_000,
            sublinear_tf=True,
        )
        self.meta_scaler = StandardScaler()
        self.clf = LogisticRegression(C=c_reg, max_iter=max_iter, random_state=42)

    def _transform_features(self, sample: TextSample, *, fit: bool) -> csr_matrix:
        meta = _build_meta_matrix(sample)
        if fit:
            x_word = self.word_vec.fit_transform(sample.texts)
            x_char = self.char_vec.fit_transform(sample.texts)
            x_meta = csr_matrix(self.meta_scaler.fit_transform(meta))
        else:
            x_word = self.word_vec.transform(sample.texts)
            x_char = self.char_vec.transform(sample.texts)
            x_meta = csr_matrix(self.meta_scaler.transform(meta))
        return hstack([x_word, x_char, x_meta], format="csr")

    def fit(self, sample: TextSample, y: np.ndarray) -> TextModelWrapper:
        x = self._transform_features(sample, fit=True)
        self.clf.fit(x, y)
        return self

    def predict_proba(self, sample: TextSample) -> np.ndarray:
        x = self._transform_features(sample, fit=False)
        return np.asarray(self.clf.predict_proba(x), dtype=np.float64)


class ImageModelWrapper:
    """Model B: standardized ResNet-18 embeddings -> LogisticRegression."""

    def __init__(self, c_reg: float = 0.1, max_iter: int = 1000) -> None:
        self.c_reg = c_reg
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=c_reg, max_iter=max_iter, random_state=42)

    def fit(self, embeddings: np.ndarray, y: np.ndarray) -> ImageModelWrapper:
        x = self.scaler.fit_transform(embeddings)
        self.clf.fit(x, y)
        return self

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        x = self.scaler.transform(embeddings)
        return np.asarray(self.clf.predict_proba(x), dtype=np.float64)


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class MulticlassProbCalibrator:
    """One-vs-rest probability calibrator (Platt sigmoid or isotonic) with row normalization."""

    def __init__(self, method: Literal["sigmoid", "isotonic"] = "sigmoid") -> None:
        if method not in ("sigmoid", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self._calibrators: list[Any] = []
        self._n_classes = 0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> MulticlassProbCalibrator:
        probs = np.asarray(probs, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.int64)
        self._n_classes = probs.shape[1]
        self._calibrators = []

        for k in range(self._n_classes):
            y_bin = (y_true == k).astype(np.int64)
            if self.method == "sigmoid":
                cal = LogisticRegression(C=1e6, max_iter=500)
                cal.fit(_logit(probs[:, k]).reshape(-1, 1), y_bin)
            else:
                cal = IsotonicRegression(out_of_bounds="clip")
                cal.fit(probs[:, k], y_bin)
            self._calibrators.append(cal)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=np.float64)
        out = np.zeros_like(probs, dtype=np.float64)
        for k, cal in enumerate(self._calibrators):
            if self.method == "sigmoid":
                out[:, k] = cal.predict_proba(_logit(probs[:, k]).reshape(-1, 1))[:, 1]
            else:
                out[:, k] = cal.predict(probs[:, k])
        out = np.clip(out, 1e-12, None)
        row_sums = out.sum(axis=1, keepdims=True)
        return out / np.where(row_sums > 0.0, row_sums, 1.0)


def oof_calibrate(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    method: Literal["sigmoid", "isotonic"] = "sigmoid",
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Produce honest out-of-fold calibrated probabilities on the validation split."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    oof = np.zeros_like(probs, dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, hold_idx in skf.split(probs, y_true):
        cal = MulticlassProbCalibrator(method=method).fit(probs[fit_idx], y_true[fit_idx])
        oof[hold_idx] = cal.predict_proba(probs[hold_idx])
    return oof


class LateFusionModel:
    """Model C: weighted late fusion of Model A (text) and Model B (image) probabilities."""

    def __init__(self, text_weight: float = 0.5, near_empty_fallback_to_image: bool = True) -> None:
        if not 0.0 <= text_weight <= 1.0:
            raise ValueError(f"text_weight must be in [0, 1], got {text_weight}")
        self.text_weight = float(text_weight)
        self.near_empty_fallback_to_image = near_empty_fallback_to_image

    def predict_proba(
        self,
        probs_text: np.ndarray,
        probs_image: np.ndarray,
        is_near_empty: np.ndarray | None = None,
    ) -> np.ndarray:
        probs_text = np.asarray(probs_text, dtype=np.float64)
        probs_image = np.asarray(probs_image, dtype=np.float64)
        fused = self.text_weight * probs_text + (1.0 - self.text_weight) * probs_image
        if self.near_empty_fallback_to_image and is_near_empty is not None:
            mask = np.asarray(is_near_empty, dtype=bool)
            fused[mask] = probs_image[mask]
        row_sums = fused.sum(axis=1, keepdims=True)
        return fused / np.where(row_sums > 0.0, row_sums, 1.0)
