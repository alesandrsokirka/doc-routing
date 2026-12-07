"""Configuration settings for doc-routing."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_ocr_workers() -> int:
    return min(12, os.cpu_count() or 4)


class DocRoutingConfig(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dataset_repo: str = Field(
        default="chainyo/rvl-cdip",
        description="Hugging Face Parquet dataset repository for RVL-CDIP.",
    )
    seed: int = Field(default=42, description="Random seed for stratified subset sampling and splits.")
    train_per_class: int = Field(default=200, ge=1)
    test_per_class: int = Field(default=50, ge=1)
    val_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    near_empty_char_threshold: int = Field(
        default=20,
        ge=0,
        description="Documents with fewer extracted characters than this are flagged near-empty.",
    )
    ocr_workers: int = Field(default_factory=_default_ocr_workers, ge=1)
    embedding_batch_size: int = Field(default=64, ge=1)
    tesseract_cmd: str | None = Field(
        default=None,
        description="Optional path to the tesseract executable.",
    )

    data_dir: Path = Field(default=Path("data"))
    images_dir: Path = Field(default=Path("data/images"))
    manifest_path: Path = Field(default=Path("data/manifest.csv"))
    splits_path: Path = Field(default=Path("data/splits.csv"))
    ocr_cache_path: Path = Field(default=Path("data/ocr/ocr.parquet"))
    embeddings_cache_path: Path = Field(default=Path("data/embeddings/resnet18.parquet"))
    models_dir: Path = Field(default=Path("models"))
    profile_output_path: Path = Field(default=Path("docs/data_profile.md"))
    results_output_path: Path = Field(default=Path("docs/results.md"))
    charts_dir: Path = Field(default=Path("docs/img"))

    def resolve_tesseract_cmd(self) -> str:
        """Locate the Tesseract OCR binary from config, PATH, or standard Windows paths."""
        if self.tesseract_cmd:
            return self.tesseract_cmd
        on_path = shutil.which("tesseract")
        if on_path:
            return on_path
        candidates = [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(
            "Tesseract OCR executable not found. Install Tesseract or set TESSERACT_CMD."
        )
