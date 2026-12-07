"""Shared test helpers for doc-routing."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def create_sample_png(path: Path, *, size: tuple[int, int] = (120, 160), color: int = 240) -> tuple[int, int, str]:
    """Create a valid grayscale PNG image and return (width, height, sha256)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", size, color=color)
    img.save(path, format="PNG")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return size[0], size[1], digest
