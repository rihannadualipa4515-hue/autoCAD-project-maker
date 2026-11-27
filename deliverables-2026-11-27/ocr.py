"""
Step 3 — Text & dimension recognition.

Reads room names, numbers and dimension strings from the plan and keeps their
positions. Two engines are supported:

* **EasyOCR**  — best accuracy, heavier dependency (torch).
* **Tesseract** — via pytesseract, light and fast, needs the tesseract binary.

`engine="auto"` prefers EasyOCR when importable, otherwise Tesseract.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..config import OCRConfig
from .model import TextItem

log = logging.getLogger(__name__)

# Matches "3600", "3.60 m", "3,60", "12'-6\"", "1200 mm", "Ø 900"
_DIM_RE = re.compile(
    r"^\s*(?:[Øø⌀]\s*)?"
    r"(?P<num>\d{1,3}(?:[.,]\d{1,3})?|\d+(?:[.,]\d+)?)"
    r"\s*(?P<unit>mm|cm|m|in|ft|'|\")?\s*$",
    re.IGNORECASE,
)
_FEET_INCH_RE = re.compile(r"^\s*(\d+)\s*'\s*[-–]?\s*(\d+)?\s*\"?\s*$")


def _prepare_for_ocr(binary: np.ndarray, upscale: float) -> np.ndarray:
    """OCR wants dark text on a light background, at a decent size."""
    img = cv2.bitwise_not(binary)  # ink -> black on white
    if upscale and upscale != 1.0:
        img = cv2.resize(img, None, fx=upscale, fy=upscale,
                         interpolation=cv2.INTER_CUBIC)
    return img


def _classify(text: str) -> str:
    """Classify a recognised string as a dimension, a number or a label."""
    t = text.strip()
    if not t:
        return "label"
    if _FEET_INCH_RE.match(t):
        return "dimension"
    m = _DIM_RE.match(t)
    if m and m.group("num"):
        # A bare small integer is more likely a room number than a dimension.
        try:
            val = float(m.group("num").replace(",", "."))
        except ValueError:
            return "label"
        if m.group("unit") or val >= 300:
            return "dimension"
        return "number"
    return "label"


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #
def _merge_words(items: List[TextItem]) -> List[TextItem]:
    """
    Merge adjacent words on the same baseline into one phrase.

    Tesseract returns "LIVING" and "ROOM" as separate boxes; a room label
    should be a single TEXT entity.
    """
    if not items:
        return []

    items = sorted(items, key=lambda t: (round(t.y / 12.0), t.x))
    merged: List[TextItem] = []
    for it in items:
        if merged:
            prev = merged[-1]
            same_line = abs(prev.y - it.y) <= max(prev.h, it.h) * 0.6
            gap = it.x - (prev.x + prev.w)
            close = -2.0 <= gap <= max(prev.h, it.h) * 1.2
            if same_line and close:
                prev.text = f"{prev.text} {it.text}".strip()
                x2 = max(prev.x + prev.w, it.x + it.w)
                y2 = max(prev.y + prev.h, it.y + it.h)
                prev.w = x2 - prev.x
                prev.h = y2 - prev.y
                prev.confidence = min(prev.confidence, it.confidence)
                prev.kind = _classify(prev.text)
                continue
        merged.append(it)
    return merged


def _run_tesseract(img: np.ndarray, cfg: OCRConfig) -> List[TextItem]:
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError:
        log.warning("pytesseract not installed — skipping Tesseract OCR")
        return []

    # PSM 6 (uniform block) reads plan labels far better than PSM 11 (sparse).
    # Try 6 first, then 12 (sparse) as a fallback for scattered annotations.
    data = None
    for psm in (6, 12, 11):
        try:
            candidate = pytesseract.image_to_data(
                img, lang=cfg.languages, config=f"--psm {psm}",
                output_type=Output.DICT,
            )
        except Exception as exc:  # noqa: BLE001 - tesseract binary may be missing
            log.warning("Tesseract failed (is the binary installed?): %s", exc)
            return []
        words = [t for t in candidate.get("text", []) if (t or "").strip()]
        if words:
            data = candidate
            log.debug("Tesseract PSM %d found %d word(s)", psm, len(words))
            break

    if data is None:
        return []

    items: List[TextItem] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        conf = float(data["conf"][i]) / 100.0
        if conf < cfg.min_confidence:
            continue
        h = float(data["height"][i])
        if h < cfg.min_text_height_px:
            continue
        items.append(TextItem(
            text=text,
            x=float(data["left"][i]),
            y=float(data["top"][i]),
            w=float(data["width"][i]),
            h=h,
            confidence=conf,
            kind=_classify(text),
        ))
    return _merge_words(items)


def _run_easyocr(img: np.ndarray, cfg: OCRConfig) -> List[TextItem]:
    try:
        import easyocr
    except ImportError:
        log.warning("easyocr not installed — skipping EasyOCR")
        return []

    langs = [c.strip() for c in cfg.languages.split(",") if c.strip()] or ["en"]
    # EasyOCR uses ISO codes like 'en'; map a tesseract-style 'eng'.
    langs = ["en" if c in ("eng", "en") else c for c in langs]
    try:
        reader = easyocr.Reader(langs, gpu=False, verbose=False)
        results = reader.readtext(img, detail=1, paragraph=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("EasyOCR failed: %s", exc)
        return []

    items: List[TextItem] = []
    for box, text, conf in results:
        text = (text or "").strip()
        if not text or conf < cfg.min_confidence:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x, y = min(xs), min(ys)
        w, h = max(xs) - x, max(ys) - y
        if h < cfg.min_text_height_px:
            continue
        items.append(TextItem(text=text, x=float(x), y=float(y),
                              w=float(w), h=float(h), confidence=float(conf),
                              kind=_classify(text)))
    return items


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def recognize_text(binary: np.ndarray, cfg: Optional[OCRConfig] = None
                   ) -> List[TextItem]:
    """Run OCR on a binarised plan and return positioned text items."""
    cfg = cfg or OCRConfig()
    img = _prepare_for_ocr(binary, cfg.upscale_for_ocr)

    engine = cfg.engine.lower()
    items: List[TextItem] = []
    if engine in ("auto", "easyocr"):
        items = _run_easyocr(img, cfg)
        if not items and engine == "auto":
            log.info("EasyOCR produced nothing — falling back to Tesseract")
            items = _run_tesseract(img, cfg)
    elif engine == "tesseract":
        items = _run_tesseract(img, cfg)
    else:
        raise ValueError(f"Unknown OCR engine '{cfg.engine}' (auto|easyocr|tesseract)")

    # Undo the OCR upscale so coordinates match the detection image.
    if cfg.upscale_for_ocr and cfg.upscale_for_ocr != 1.0:
        s = cfg.upscale_for_ocr
        for it in items:
            it.x /= s
            it.y /= s
            it.w /= s
            it.h /= s

    if not cfg.detect_dimensions:
        for it in items:
            if it.kind == "dimension":
                it.kind = "label"

    log.info("OCR: %d text item(s) (%d dimension-like)",
             len(items), sum(1 for i in items if i.kind == "dimension"))
    return items


# --------------------------------------------------------------------------- #
# Dimension parsing (used by scale.py)
# --------------------------------------------------------------------------- #
def parse_dimension_mm(text: str) -> Optional[float]:
    """
    Parse a dimension string into millimetres.

    Handles: "3600", "3600 mm", "3.60 m", "3,60", "120 cm", "12'-6\\"", "8'".
    Returns None when the string is not a dimension.
    """
    t = text.strip().replace(" ", "")
    if not t:
        return None

    m = _FEET_INCH_RE.match(t)
    if m:
        feet = float(m.group(1))
        inches = float(m.group(2)) if m.group(2) else 0.0
        return (feet * 12 + inches) * 25.4

    m = _DIM_RE.match(t)
    if not m or not m.group("num"):
        return None
    try:
        val = float(m.group("num").replace(",", "."))
    except ValueError:
        return None

    unit = (m.group("unit") or "").lower()
    if unit == "mm":
        return val
    if unit == "cm":
        return val * 10.0
    if unit == "m":
        return val * 1000.0
    if unit == "in" or unit == '"':
        return val * 25.4
    if unit == "ft" or unit == "'":
        return val * 304.8
    # No unit: architectural drawings are almost always in millimetres.
    return val if val >= 100 else None
