"""Benchmark indexing and deterministic RGB preprocessing for validation."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from PIL import Image


_COUNTS = {"kodak": 24, "tecnick": 100, "div2k": 100, "clic": 41}
_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_PATTERNS = {
    "kodak": r"(?:kodim|kodak[_-]?)?(\d{1,2})",
    "tecnick": r"(?:rgb_or_1200x1200_)?(\d{1,3})",
    "div2k": r"(\d{1,4})",
    "clic": r"(\d{1,3})(?:[_-].+)?",
}
# Digest of sorted filename stems, joined by LF. No image data is required.
_CLIC_ORDER = "cd186a38aaf090920285765f1f50521e5b6491da74920ef4fc10b9265b86e8fb"


def _image_index(file: Path, dataset: str) -> int:
    match = re.fullmatch(_PATTERNS[dataset], file.stem, re.IGNORECASE)
    if not match:
        if dataset == "clic":
            raise ValueError(
                "Expected the 41 original CLIC Professional validation filenames. "
                "For a single image, give its 1-based index. For subsets, prefix "
                "each name with its original position, e.g. 007_name.png."
            )
        raise ValueError(
            f"Cannot infer the original {dataset} index for {file.name}. "
            "Pass a single file with its 1-based index or use the original filenames."
        )
    value = int(match.group(1))
    if dataset == "div2k" and 801 <= value <= 900:
        return value - 800
    return value


def records(
    path: Path, dataset: str, index: int | None = None
) -> list[tuple[int, Path]]:
    """Return (1-based index, file) pairs. Channel draws depend on these indices.

    Pass one image or a flat image directory. For CLIC subsets, prefix filenames
    with their original position, e.g. 007_name.png, or select from the complete
    41-image list returned by this function. Custom folders use filename order.
    """
    path = Path(path).expanduser()
    if dataset not in _COUNTS and dataset != "custom":
        raise ValueError(f"Unknown dataset: {dataset}")
    if path.is_file():
        files = [path]
    elif path.is_dir():
        if index is not None:
            raise ValueError("An explicit index is only valid for a single image.")
        files = [
            p for p in path.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _EXTENSIONS
        ]
        files.sort(key=lambda p: p.name)
        if not files:
            raise ValueError(f"No image files found in {path}")
    else:
        raise FileNotFoundError(path)

    if index is not None:
        pairs = [(index, path)]
    elif dataset == "custom":
        pairs = list(enumerate(files, 1))
    else:
        if dataset == "clic" and len(files) == _COUNTS["clic"]:
            order = "\n".join(p.stem for p in files).encode("utf-8")
            if hashlib.sha256(order).hexdigest() == _CLIC_ORDER:
                return list(enumerate(files, 1))
        pairs = [(_image_index(p, dataset), p) for p in files]

    seen = set()
    for i, file in pairs:
        if i < 1 or (dataset in _COUNTS and i > _COUNTS[dataset]):
            raise ValueError(f"Index {i} is out of range for {dataset}: {file.name}")
        if i in seen:
            raise ValueError(f"Duplicate image index {i} in {path}")
        seen.add(i)
    return sorted(pairs)


def load_crop(path: Path) -> Image.Image:
    """Decode to RGB and take the central 256 × 256 pixels without resizing."""
    with Image.open(path) as image:
        w, h = image.size
        if min(w, h) < 256:
            raise ValueError(f"Expected at least 256 × 256 pixels, got {w} × {h}: {path}")
        x, y = (w - 256) // 2, (h - 256) // 2
        return image.convert("RGB").crop((x, y, x + 256, y + 256))
