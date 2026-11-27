"""
Step 4 — Scale calibration.

Determines how many millimetres one pixel represents, using (in priority order):

1. **User reference** — a known real length and its pixel length
   (`--ref-length 5000 --ref-pixels 250`).
2. **Dimension text** — pairs a recognised dimension value with the length of
   the nearest wall segment it annotates.
3. **Drawing scale** — `--scale 1:100` combined with an assumed print DPI.
4. **A4 page assumption** — last resort, assumes the image is an A4 sheet.

The result is stored on the PlanModel as `mm_per_px`; `cad_writer` uses it to
convert every pixel coordinate to millimetres and flips the Y axis.
"""

from __future__ import annotations

import logging
import math
import re
from typing import List, Optional, Sequence, Tuple

from ..config import ScaleConfig
from .model import PlanModel, Segment, TextItem
from .ocr import parse_dimension_mm

log = logging.getLogger(__name__)

# A4 landscape is 297 x 210 mm; used only for the last-resort assumption.
A4_LONG_MM = 297.0
A4_SHORT_MM = 210.0


def parse_scale_string(scale: str) -> Optional[float]:
    """Parse '1:100' / '1/50' / '100' into the denominator (100.0, 50.0, 100.0)."""
    if not scale:
        return None
    s = scale.strip().replace(" ", "")
    m = re.match(r"^1\s*[:/]\s*(\d+(?:\.\d+)?)$", s)
    if m:
        return float(m.group(1))
    try:
        val = float(s)
        return val if val > 0 else None
    except ValueError:
        return None


def _nearest_wall_length(px: float, py: float,
                         walls: Sequence[Segment]) -> Optional[float]:
    """Length (px) of the wall segment whose midpoint is closest to a point."""
    best: Optional[Segment] = None
    best_d = float("inf")
    for w in walls:
        mx, my = w.midpoint
        d = math.hypot(mx - px, my - py)
        if d < best_d:
            best_d, best = d, w
    if best is None:
        return None
    # Only trust the pairing when the text sits reasonably near the wall.
    if best_d > max(120.0, best.length * 0.75):
        return None
    return best.length


def calibrate_from_dimensions(texts: Sequence[TextItem],
                              walls: Sequence[Segment]) -> Tuple[Optional[float], int]:
    """
    Estimate mm/px by pairing dimension texts with nearby wall lengths.

    Returns (mm_per_px, number_of_pairs_used).
    """
    ratios: List[float] = []
    for t in texts:
        if t.kind != "dimension":
            continue
        mm = parse_dimension_mm(t.text)
        if not mm or mm <= 0:
            continue
        cx, cy = t.center
        px_len = _nearest_wall_length(cx, cy, walls)
        if not px_len or px_len < 10:
            continue
        ratio = mm / px_len
        # Reject absurd ratios (a 3 m wall cannot be 2 px or 5000 px long).
        if 0.05 <= ratio <= 500.0:
            ratios.append(ratio)

    if not ratios:
        return None, 0

    ratios.sort()
    median = ratios[len(ratios) // 2]
    # Keep only ratios within 3x of the median, then average.
    kept = [r for r in ratios if median / 3.0 <= r <= median * 3.0]
    mm_per_px = sum(kept) / len(kept)
    log.info("Scale from dimensions: %.4f mm/px (%d pair(s))", mm_per_px, len(kept))
    return mm_per_px, len(kept)


def calibrate_from_scale_string(scale: str, image_width_px: int,
                                assumed_dpi: float = 150.0) -> Optional[float]:
    """
    Convert a drawing scale (1:N) plus an assumed print DPI into mm/px.

    At 1:100, 1 mm on paper = 100 mm in reality. One pixel at `dpi` is
    25.4/dpi mm on paper, so mm_per_px = (25.4/dpi) * N.
    """
    denom = parse_scale_string(scale)
    if not denom:
        return None
    mm_per_px = (25.4 / assumed_dpi) * denom
    log.info("Scale from '%s' at %.0f dpi: %.4f mm/px", scale, assumed_dpi, mm_per_px)
    return mm_per_px


def calibrate_from_a4(image_size: Tuple[int, int]) -> float:
    """Assume the drawing fills an A4 sheet; derive mm/px from the long side."""
    w, h = image_size
    long_px = max(w, h)
    if long_px <= 0:
        return 1.0
    mm_per_px = A4_LONG_MM / long_px
    log.info("Scale from A4 assumption: %.4f mm/px", mm_per_px)
    return mm_per_px


def calibrate(model: PlanModel, cfg: Optional[ScaleConfig] = None) -> PlanModel:
    """Determine and store the scale on the model. Mutates and returns it."""
    cfg = cfg or ScaleConfig()

    # 1) Explicit user reference.
    if cfg.reference_length_mm and cfg.reference_pixels and cfg.reference_pixels > 0:
        model.mm_per_px = cfg.reference_length_mm / cfg.reference_pixels
        model.scale_method = "user_reference"
        model.scale_confidence = 1.0
        log.info("Scale from user reference: %.4f mm/px", model.mm_per_px)
        return model

    # 2) Dimension text paired with walls.
    mm_per_px, pairs = calibrate_from_dimensions(model.texts, model.walls())
    if mm_per_px:
        model.mm_per_px = mm_per_px
        model.scale_method = "dimension_text"
        model.scale_confidence = min(0.95, 0.5 + 0.1 * pairs)
        return model

    # 3) Drawing scale string.
    mm_per_px = calibrate_from_scale_string(cfg.default_scale, model.image_size[0])
    if mm_per_px:
        model.mm_per_px = mm_per_px
        model.scale_method = f"scale_string:{cfg.default_scale}"
        model.scale_confidence = 0.4
        return model

    # 4) A4 assumption.
    model.mm_per_px = calibrate_from_a4(model.image_size)
    model.scale_method = "a4_assumption"
    model.scale_confidence = 0.15
    log.warning("No reliable scale source — falling back to A4 assumption")
    return model


def unit_to_mm_factor(units: str) -> float:
    """Factor converting one drawing unit into millimetres."""
    u = (units or "mm").lower()
    return {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}.get(u, 1.0)
