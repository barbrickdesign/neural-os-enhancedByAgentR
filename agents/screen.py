"""
Screen reading utilities for NeuralOS agents
=============================================
Helpers for converting raw PIL Image frames into text and structured
information that agents can act upon.

OCR is performed with Tesseract via the ``pytesseract`` package (optional
dependency).  If Tesseract is not installed the helpers that require OCR will
raise ``ImportError`` with an informative message.

Color-based heuristics (no Tesseract required) are also available for
detecting taskbars, menu bars, and other structural elements.
"""

from __future__ import annotations

import importlib
import logging
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Lazy import of pytesseract
# ──────────────────────────────────────────────────────────────────────────────

def _require_tesseract():
    """Raise a helpful error if pytesseract / Tesseract is not available."""
    try:
        return importlib.import_module("pytesseract")
    except ImportError as exc:
        raise ImportError(
            "pytesseract is required for OCR features. "
            "Install it with: pip install pytesseract\n"
            "You also need the Tesseract binary: "
            "https://github.com/tesseract-ocr/tesseract"
        ) from exc


# ──────────────────────────────────────────────────────────────────────────────
# Basic helpers
# ──────────────────────────────────────────────────────────────────────────────

def crop_region(
    image: Image.Image,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> Image.Image:
    """Return a cropped sub-image."""
    return image.crop((left, top, right, bottom))


def scale_up(image: Image.Image, factor: int = 2) -> Image.Image:
    """
    Upscale *image* by *factor* using nearest-neighbour resampling.

    Upscaling small neural-rendered images before OCR usually improves
    Tesseract accuracy.
    """
    w, h = image.size
    return image.resize((w * factor, h * factor), Image.NEAREST)


# ──────────────────────────────────────────────────────────────────────────────
# OCR
# ──────────────────────────────────────────────────────────────────────────────

def ocr_image(
    image: Image.Image,
    scale: int = 3,
    psm: int = 6,
    lang: str = "eng",
) -> str:
    """
    Run Tesseract OCR on *image* and return the extracted text.

    Parameters
    ----------
    image : PIL.Image
        Source image (will be upscaled before OCR).
    scale : int
        Upscaling factor applied before OCR.
    psm : int
        Tesseract page-segmentation mode (6 = uniform block of text).
    lang : str
        Tesseract language code.

    Returns
    -------
    str
        Extracted text (may contain noise from the neural-rendered image).
    """
    pytesseract = _require_tesseract()
    img = scale_up(image, factor=scale).convert("L")  # greyscale
    config = f"--psm {psm} --oem 1"
    text = pytesseract.image_to_string(img, lang=lang, config=config)
    return text.strip()


def ocr_region(
    image: Image.Image,
    left: int,
    top: int,
    right: int,
    bottom: int,
    **kwargs,
) -> str:
    """Crop *image* to the given bounding box and run OCR."""
    return ocr_image(crop_region(image, left, top, right, bottom), **kwargs)


def find_text_in_image(
    image: Image.Image,
    target: str,
    case_sensitive: bool = False,
) -> bool:
    """
    Return True if *target* appears anywhere in the OCR output of *image*.
    """
    text = ocr_image(image)
    if not case_sensitive:
        return target.lower() in text.lower()
    return target in text


# ──────────────────────────────────────────────────────────────────────────────
# Terminal output reading
# ──────────────────────────────────────────────────────────────────────────────

# Approximate bounding box of the terminal window in a maximised Xfce Terminal
# at 512 × 384.  The terminal usually covers most of the screen.
TERMINAL_REGION = (0, 20, 512, 355)   # (left, top, right, bottom)

# Characters that appear in typical bash prompts – used to detect the end
# of a command's output.
PROMPT_PATTERNS = ["$", "#", "❯", "➜"]


def read_terminal(
    image: Image.Image,
    region: Tuple[int, int, int, int] = TERMINAL_REGION,
) -> str:
    """
    Extract text from the terminal area of the screen.

    Parameters
    ----------
    image : PIL.Image
        Full-screen rendered frame.
    region : tuple
        (left, top, right, bottom) bounding box of the terminal window.

    Returns
    -------
    str
        Raw OCR output from the terminal region.
    """
    return ocr_region(image, *region, psm=6)


def last_prompt_line(terminal_text: str) -> Optional[str]:
    """
    Given OCR-extracted terminal text, return the last line that looks like a
    shell prompt, or None if none is found.
    """
    for line in reversed(terminal_text.splitlines()):
        stripped = line.strip()
        for pat in PROMPT_PATTERNS:
            if pat in stripped:
                return stripped
    return None


def command_output(terminal_text: str, command: str) -> str:
    """
    Extract the output produced by *command* from a block of terminal text.

    This looks for the first occurrence of a line containing *command* and
    returns everything between that line and the next prompt line.
    """
    lines = terminal_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if command.strip() in line:
            start = i + 1
            break

    if start is None:
        return ""

    output_lines: List[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if any(pat in stripped for pat in PROMPT_PATTERNS):
            break
        output_lines.append(line)
    return "\n".join(output_lines).strip()


# ──────────────────────────────────────────────────────────────────────────────
# Color-based structural detection (no Tesseract required)
# ──────────────────────────────────────────────────────────────────────────────

def detect_panel_y(image: Image.Image) -> Optional[int]:
    """
    Estimate the y-coordinate of the top edge of the bottom taskbar panel.

    The XFCE panel is typically a uniform dark-grey strip at the bottom of
    the screen.  We detect it by looking for a predominantly dark horizontal
    band near the bottom.

    Returns None if no panel is detected.
    """
    arr = np.array(image.convert("L"))  # greyscale
    height = arr.shape[0]
    # Scan bottom 50px upwards
    for y in range(height - 1, height - 50, -1):
        row = arr[y]
        if row.mean() < 80 and row.std() < 30:
            return y
    return None


def mean_brightness(image: Image.Image, region: Tuple[int, int, int, int]) -> float:
    """Return the mean pixel brightness (0–255) of *region*."""
    arr = np.array(crop_region(image, *region).convert("L"), dtype=float)
    return float(arr.mean())


def is_dark_background(image: Image.Image, region: Tuple[int, int, int, int]) -> bool:
    """
    Return True if *region* has a dark background – a simple heuristic for
    detecting that a terminal window is open.
    """
    return mean_brightness(image, region) < 80


def save_frame(image: Image.Image, path: str) -> None:
    """Save *image* to *path* for debugging purposes."""
    image.save(path)
    logger.debug("Frame saved to %s", path)
