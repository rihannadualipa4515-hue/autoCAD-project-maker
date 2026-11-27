"""
Step 2 — Structure detection.

Detects the four things a floor plan is made of:

* **walls**   — thick strokes, found with a morphological "thick-stroke" mask,
                HoughLinesP and (optionally) the LSD line detector, then merged
                into collinear runs and snapped to 0°/90°.
* **doors**   — quarter-circle swing arcs (HoughCircles + arc validation) with
                their leaf line.
* **windows** — pairs of parallel thin lines sitting inside a wall run.
* **rooms**   — closed contours of the wall mask.

An optional vision-LLM pass (Anthropic) can label rooms and sanity-check the
detection; it is entirely optional and degrades gracefully when unavailable.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import DetectConfig
from .model import Arc, Door, PlanModel, Room, Segment, Window, polygon_area

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Small geometry helpers (also used by cleanup.py)
# --------------------------------------------------------------------------- #
def angle_between(a: Segment, b: Segment) -> float:
    """Smallest absolute angle difference between two segments, in degrees."""
    d = abs(a.angle_deg - b.angle_deg) % 180.0
    return min(d, 180.0 - d)


def is_orthogonal(seg: Segment, tol: float) -> bool:
    a = seg.angle_deg
    return min(abs(a - 0.0), abs(a - 90.0), abs(a - 180.0)) <= tol


def snap_to_orthogonal(seg: Segment, tol_deg: float) -> Segment:
    """Snap a nearly-horizontal/vertical segment exactly onto the axis."""
    a = seg.angle_deg
    if min(abs(a), abs(a - 180.0)) <= tol_deg:
        y = (seg.y1 + seg.y2) / 2.0
        return Segment(seg.x1, y, seg.x2, y, seg.thickness, seg.kind, seg.confidence)
    if abs(a - 90.0) <= tol_deg:
        x = (seg.x1 + seg.x2) / 2.0
        return Segment(x, seg.y1, x, seg.y2, seg.thickness, seg.kind, seg.confidence)
    return seg


def _project(seg: Segment, origin: Tuple[float, float]) -> Tuple[float, float]:
    """Project both endpoints onto the segment's direction, relative to origin."""
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    t1 = (seg.x1 - origin[0]) * ux + (seg.y1 - origin[1]) * uy
    t2 = (seg.x2 - origin[0]) * ux + (seg.y2 - origin[1]) * uy
    return (min(t1, t2), max(t1, t2))


def merge_collinear(segments: Sequence[Segment], angle_tol: float,
                    gap_px: float, offset_tol: float = 4.0) -> List[Segment]:
    """
    Merge segments that lie on the same line and are close/overlapping.

    Greedy O(n^2) merge — fine for the few hundred segments a plan produces.
    """
    remaining = list(segments)
    merged: List[Segment] = []

    while remaining:
        base = remaining.pop(0)
        changed = True
        while changed:
            changed = False
            for i, other in enumerate(remaining):
                if angle_between(base, other) > angle_tol:
                    continue
                # Perpendicular offset between the two lines.
                if base.distance_to_point(other.x1, other.y1) > offset_tol:
                    continue
                if base.distance_to_point(other.x2, other.y2) > offset_tol:
                    continue
                # Projection overlap / gap along the base direction.
                t1, t2 = _project(base, base.p1)
                u1, u2 = _project(other, base.p1)
                gap = max(u1 - t2, t1 - u2)
                if gap > gap_px:
                    continue
                # Merge: extend base to cover both.
                lo = min(t1, u1)
                hi = max(t2, u2)
                dx, dy = base.x2 - base.x1, base.y2 - base.y1
                norm = math.hypot(dx, dy) or 1.0
                ux, uy = dx / norm, dy / norm
                nx, ny = base.x1 + ux * lo, base.y1 + uy * lo
                fx, fy = base.x1 + ux * hi, base.y1 + uy * hi
                base = Segment(nx, ny, fx, fy,
                               max(base.thickness, other.thickness),
                               base.kind,
                               max(base.confidence, other.confidence))
                remaining.pop(i)
                changed = True
                break
        merged.append(base)
    return merged


# --------------------------------------------------------------------------- #
# Wall detection
# --------------------------------------------------------------------------- #
def _thick_stroke_mask(binary: np.ndarray, min_thickness: int) -> np.ndarray:
    """
    Keep only strokes at least `min_thickness` px wide (walls, not text/symbols).

    Uses the distance transform rather than erosion: a pixel belongs to a thick
    stroke when its distance to the nearest background pixel is at least half
    the required width. This separates a 10 px wall from a 2 px glazing line
    reliably, which plain 3x3 erosion does not.
    """
    src = (binary > 0).astype(np.uint8)
    dist = cv2.distanceTransform(src, cv2.DIST_L2, 5)
    core = (dist >= max(1.0, min_thickness / 2.0)).astype(np.uint8) * 255
    if not core.any():
        return core
    # Grow the core back out to the stroke's full width.
    k = max(2, int(min_thickness))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(core, kernel, iterations=1)


def _mask_text_regions(binary: np.ndarray, texts: Sequence) -> np.ndarray:
    """Blank out recognised text boxes so glyphs are not read as symbols."""
    if not texts:
        return binary
    out = binary.copy()
    h, w = out.shape[:2]
    for t in texts:
        x0 = max(0, int(t.x) - 3)
        y0 = max(0, int(t.y) - 3)
        x1 = min(w, int(t.x + t.w) + 3)
        y1 = min(h, int(t.y + t.h) + 3)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = 0
    return out


def _hough_segments(mask: np.ndarray, cfg: DetectConfig) -> List[Segment]:
    lines = cv2.HoughLinesP(
        mask, 1, np.pi / 180.0,
        threshold=cfg.hough_threshold,
        minLineLength=cfg.hough_min_line_len,
        maxLineGap=cfg.hough_max_line_gap,
    )
    out: List[Segment] = []
    if lines is None:
        return out
    arr = np.asarray(lines)
    if arr.ndim == 3:          # OpenCV 4: (N, 1, 4)
        arr = arr[:, 0, :]
    for x1, y1, x2, y2 in arr.reshape(-1, 4):
        seg = Segment(float(x1), float(y1), float(x2), float(y2), kind="wall")
        if seg.length >= cfg.wall_min_length_px:
            out.append(seg)
    return out


def _lsd_segments(gray: np.ndarray, cfg: DetectConfig) -> List[Segment]:
    """Line Segment Detector — good at thin, precise edges."""
    out: List[Segment] = []
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detected = lsd.detect(gray)[0]
        if detected is None:
            return out
        arr = np.asarray(detected)
        if arr.ndim == 3:      # OpenCV 4: (N, 1, 4)
            arr = arr[:, 0, :]
        for row in arr.reshape(-1, 4):
            x1, y1, x2, y2 = row
            seg = Segment(float(x1), float(y1), float(x2), float(y2), kind="wall")
            if seg.length >= cfg.wall_min_length_px:
                out.append(seg)
    except (AttributeError, cv2.error) as exc:  # LSD removed in some builds
        log.debug("LSD unavailable: %s", exc)
    return out


def _estimate_thickness(binary: np.ndarray, seg: Segment) -> float:
    """Sample the stroke width perpendicular to a segment."""
    h, w = binary.shape[:2]
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    norm = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / norm, dx / norm
    widths: List[float] = []
    steps = max(3, int(seg.length / 6))
    for i in range(1, steps):
        t = i / steps
        px = seg.x1 + dx * t
        py = seg.y1 + dy * t
        run = 0
        for s in range(-25, 26):
            qx, qy = int(round(px + nx * s)), int(round(py + ny * s))
            if 0 <= qx < w and 0 <= qy < h and binary[qy, qx] > 0:
                run += 1
            elif run:
                break
        if run:
            widths.append(float(run))
    return float(np.median(widths)) if widths else 0.0


def _skeleton(mask: np.ndarray) -> np.ndarray:
    """Thin a binary mask to a 1-px skeleton (single centreline per wall)."""
    try:
        from skimage.morphology import skeletonize
        return (skeletonize(mask > 0).astype(np.uint8)) * 255
    except ImportError:  # pragma: no cover - scikit-image is a hard dependency
        # Fallback: morphological thinning via repeated erosion.
        img = mask.copy()
        skel = np.zeros_like(img)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while True:
            eroded = cv2.erode(img, element)
            temp = cv2.dilate(eroded, element)
            temp = cv2.subtract(img, temp)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0:
                break
        return skel


def _recenter_on_stroke(binary: np.ndarray, seg: Segment,
                        max_shift: float = 30.0) -> Segment:
    """
    Move a segment onto the centre of the ink stroke it lies on.

    Hough/LSD often return one *edge* of a thick wall. Sampling the ink profile
    perpendicular to the segment and shifting to its centroid puts the line on
    the wall's true centreline, which is what CAD wants.
    """
    h, w = binary.shape[:2]
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    norm = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / norm, dx / norm

    shifts: List[float] = []
    steps = max(5, int(seg.length / 8))
    for i in range(1, steps):
        t = i / steps
        px = seg.x1 + dx * t
        py = seg.y1 + dy * t
        # Collect ink offsets along the perpendicular.
        offsets: List[float] = []
        for s in range(-int(max_shift), int(max_shift) + 1):
            qx, qy = int(round(px + nx * s)), int(round(py + ny * s))
            if 0 <= qx < w and 0 <= qy < h and binary[qy, qx] > 0:
                offsets.append(float(s))
        if offsets:
            shifts.append(float(np.mean(offsets)))

    if not shifts:
        return seg
    shift = float(np.median(shifts))
    if abs(shift) < 0.5:
        return seg
    return Segment(seg.x1 + nx * shift, seg.y1 + ny * shift,
                   seg.x2 + nx * shift, seg.y2 + ny * shift,
                   seg.thickness, seg.kind, seg.confidence)


def dedupe_parallel(segments: Sequence[Segment], offset_tol: float,
                    angle_tol: float = 3.0) -> List[Segment]:
    """
    Collapse parallel segments that describe the same wall.

    A thick wall produces a skeleton centreline *and* two LSD edge lines. This
    keeps the longest of each parallel cluster so one wall yields one segment.
    """
    ordered = sorted(segments, key=lambda s: s.length, reverse=True)
    kept: List[Segment] = []
    for s in ordered:
        duplicate = False
        for k in kept:
            if angle_between(s, k) > angle_tol:
                continue
            if (k.distance_to_point(s.x1, s.y1) <= offset_tol and
                    k.distance_to_point(s.x2, s.y2) <= offset_tol):
                duplicate = True
                break
        if not duplicate:
            kept.append(s)
    return kept


def detect_walls(binary: np.ndarray, gray: np.ndarray,
                 cfg: DetectConfig) -> List[Segment]:
    """
    Detect wall centre lines.

    Strategy: keep only thick strokes (walls, not text or thin symbols), thin
    them to a 1-px skeleton so each wall yields ONE centreline instead of two
    parallel edges, then run HoughLinesP on the skeleton. LSD is used as a
    secondary source on the raw grayscale for thin/curved walls.
    """
    thick = _thick_stroke_mask(binary, cfg.wall_thickness_min)
    skel = _skeleton(thick)

    candidates: List[Segment] = []
    candidates.extend(_hough_segments(skel, cfg))
    if cfg.use_lsd:
        candidates.extend(_lsd_segments(gray, cfg))

    if not candidates:
        # Fall back to the raw binary if the thick mask was empty.
        log.warning("Thick-stroke mask empty — falling back to raw binary")
        candidates.extend(_hough_segments(binary, cfg))

    if not candidates:
        log.warning("No wall candidates found — check threshold / min line length")
        return []

    candidates = [s for s in candidates if s.length >= cfg.wall_min_length_px]

    merged = merge_collinear(candidates, cfg.merge_angle_deg, cfg.wall_max_gap_px)
    snapped = [snap_to_orthogonal(s, cfg.orthogonal_snap_deg) for s in merged]
    snapped = merge_collinear(snapped, cfg.merge_angle_deg, cfg.wall_max_gap_px)

    # Measure thickness on the ORIGINAL binary (skeleton is 1 px wide).
    for s in snapped:
        s.thickness = _estimate_thickness(binary, s)

    # Put every line on the centre of its ink stroke (Hough/LSD return edges).
    snapped = [_recenter_on_stroke(binary, s) for s in snapped]

    # One wall = one centreline: collapse skeleton + LSD edge duplicates.
    # The tolerance must cover the wall's own thickness, otherwise the two
    # edges of a thick wall survive as separate "walls".
    measured = [s.thickness for s in snapped if s.thickness > 0]
    typical = float(np.median(measured)) if measured else float(cfg.wall_thickness_min)
    offset_tol = max(cfg.wall_thickness_min + 4.0, typical * 0.85)
    snapped = dedupe_parallel(snapped, offset_tol=offset_tol)

    snapped = [s for s in snapped if s.length >= cfg.wall_min_length_px]
    log.info("Walls: %d candidates -> %d merged centreline(s)",
             len(candidates), len(snapped))
    return snapped


# --------------------------------------------------------------------------- #
# Door detection
# --------------------------------------------------------------------------- #
def _arc_coverage(binary: np.ndarray, cx: float, cy: float, r: float,
                  samples: int = 72) -> Tuple[float, List[bool]]:
    """Fraction of a circle that is actually drawn (ink present)."""
    h, w = binary.shape[:2]
    hits: List[bool] = []
    for i in range(samples):
        a = 2 * math.pi * i / samples
        x = int(round(cx + r * math.cos(a)))
        y = int(round(cy + r * math.sin(a)))
        hit = False
        if 0 <= x < w and 0 <= y < h:
            y0, y1 = max(0, y - 1), min(h, y + 2)
            x0, x1 = max(0, x - 1), min(w, x + 2)
            hit = bool(binary[y0:y1, x0:x1].any())
        hits.append(hit)
    return (sum(hits) / samples if hits else 0.0), hits


def _longest_arc_run(hits: List[bool]) -> Tuple[int, int]:
    """Return (start_index, length) of the longest contiguous True run (circular)."""
    n = len(hits)
    if not any(hits):
        return (0, 0)
    doubled = hits + hits
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i, v in enumerate(doubled):
        if v:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return (best_start % n, min(best_len, n))


def _find_wall_gaps(walls: Sequence[Segment], binary: np.ndarray,
                    min_gap: float, max_gap: float) -> List[Tuple[Segment, float, float]]:
    """
    Find openings (gaps) along wall runs.

    Returns (wall, gap_start_t, gap_end_t) where t is the distance along the
    wall from its first endpoint. A gap is a stretch of the wall line with no
    thick ink — exactly where a door or window sits.
    """
    thick = _thick_stroke_mask(binary, 3)
    h, w = thick.shape[:2]
    out: List[Tuple[Segment, float, float]] = []

    for wall in walls:
        length = wall.length
        if length < min_gap * 2:
            continue
        dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
        norm = length or 1.0
        ux, uy = dx / norm, dy / norm
        nx, ny = -uy, ux

        step = 2.0
        n = int(length / step)
        if n < 4:
            continue

        solid: List[bool] = []
        for i in range(n + 1):
            t = i * step
            px = wall.x1 + ux * t
            py = wall.y1 + uy * t
            hit = False
            # Sample a small band across the wall so slight offsets don't matter.
            for s in (-2, -1, 0, 1, 2):
                qx = int(round(px + nx * s))
                qy = int(round(py + ny * s))
                if 0 <= qx < w and 0 <= qy < h and thick[qy, qx] > 0:
                    hit = True
                    break
            solid.append(hit)

        # Walk the run and collect interior gaps.
        i = 0
        while i <= n:
            if solid[i]:
                i += 1
                continue
            start = i
            while i <= n and not solid[i]:
                i += 1
            end = i - 1
            gap_len = (end - start) * step
            # Interior only: ignore gaps touching the wall's ends.
            if start <= 1 or end >= n - 1:
                continue
            if min_gap <= gap_len <= max_gap:
                out.append((wall, start * step, end * step))
    return out


def _arc_near(binary: np.ndarray, hinge: Tuple[float, float], radius: float,
              tol: float = 3.0) -> Optional[Tuple[float, float]]:
    """
    Check whether a quarter-circle arc of `radius` exists around `hinge`.

    Returns (start_deg, end_deg) of the drawn arc, or None.
    """
    coverage, hits = _arc_coverage(binary, hinge[0], hinge[1], radius)
    if coverage < 0.10:
        return None
    start, length = _longest_arc_run(hits)
    sweep = 360.0 * length / len(hits)
    if not (50.0 <= sweep <= 140.0):
        return None
    return (360.0 * start / len(hits), 360.0 * (start + length) / len(hits))


def _fit_arc(contour: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Fit a circle to a contour and return (cx, cy, r, start_deg, end_deg).

    Returns None when the contour is not a plausible quarter-circle arc.
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 12:
        return None

    # Algebraic circle fit (Kasa) — robust and dependency-free.
    x = pts[:, 0]
    y = pts[:, 1]
    a = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r_sq = sol[2] + cx ** 2 + cy ** 2
    if r_sq <= 0:
        return None
    r = float(math.sqrt(r_sq))
    if r < 8.0:
        return None

    # Residual check: points must actually lie on the circle.
    dists = np.hypot(x - cx, y - cy)
    if float(np.mean(np.abs(dists - r))) > max(2.5, r * 0.12):
        return None

    angles = np.degrees(np.arctan2(y - cy, x - cx)) % 360.0
    angles_sorted = np.sort(angles)
    # Find the largest angular gap; the arc is everything else.
    gaps = np.diff(np.concatenate([angles_sorted, [angles_sorted[0] + 360.0]]))
    gap_idx = int(np.argmax(gaps))
    sweep = 360.0 - float(gaps[gap_idx])
    if not (45.0 <= sweep <= 150.0):
        return None

    start_deg = float(angles_sorted[(gap_idx + 1) % len(angles_sorted)])
    end_deg = float(angles_sorted[gap_idx])
    return (cx, cy, r, start_deg, end_deg)


def detect_doors(binary: np.ndarray, cfg: DetectConfig,
                 walls: Optional[Sequence[Segment]] = None) -> List[Door]:
    """
    Find door symbols.

    A door is a quarter-circle swing arc plus a leaf line. We isolate thin
    strokes (the arc and leaf are thin, walls are thick), fit a circle to each
    curved component, and keep the ones that are a plausible quarter turn and
    sit next to a wall.
    """
    if not cfg.detect_doors:
        return []

    thick = _thick_stroke_mask(binary, cfg.wall_thickness_min)
    thin = cv2.subtract(binary, thick)
    contours, _ = cv2.findContours(thin, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    doors: List[Door] = []
    seen: List[Tuple[float, float]] = []

    for c in contours:
        peri = cv2.arcLength(c, True)
        if peri < cfg.door_arc_min_radius * 2:
            continue
        x, y, w, h = cv2.boundingRect(c)
        # A quarter arc's bounding box is roughly square.
        if min(w, h) < cfg.door_arc_min_radius or max(w, h) > cfg.door_arc_max_radius * 2:
            continue
        if not (0.5 <= (w / max(1, h)) <= 2.0):
            continue

        fit = _fit_arc(c)
        if fit is None:
            continue
        cx, cy, r, start_deg, end_deg = fit
        if not (cfg.door_arc_min_radius <= r <= cfg.door_arc_max_radius):
            continue

        # Must be near a wall (the hinge sits on the wall line).
        if walls:
            near = any(w.distance_to_point(cx, cy) <= max(20.0, w.thickness * 2.0)
                       for w in walls)
            if not near:
                continue

        # De-duplicate overlapping detections.
        if any(math.hypot(cx - hx, cy - hy) < r * 0.5 for hx, hy in seen):
            continue
        seen.append((cx, cy))

        a_end = math.radians(end_deg)
        doors.append(Door(
            hinge=(cx, cy),
            leaf_end=(cx + r * math.cos(a_end), cy + r * math.sin(a_end)),
            radius=r,
            start_deg=start_deg,
            end_deg=end_deg,
            width_px=r,
        ))

    log.info("Doors: %d detected", len(doors))
    return doors


# --------------------------------------------------------------------------- #
# Window detection
# --------------------------------------------------------------------------- #
def _perpendicular_runs(binary: np.ndarray, seg: Segment,
                        max_span: int = 30) -> List[int]:
    """
    Count ink runs along the perpendicular at several points of a segment.

    A plain wall gives ONE run (the wall body). A window symbol gives 2–3 runs
    (the glazing lines). This is the most reliable window discriminator.
    """
    h, w = binary.shape[:2]
    dx, dy = seg.x2 - seg.x1, seg.y2 - seg.y1
    norm = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / norm, dx / norm

    counts: List[int] = []
    steps = max(5, int(seg.length / 6))
    for i in range(1, steps):
        t = i / steps
        px = seg.x1 + dx * t
        py = seg.y1 + dy * t
        runs = 0
        in_run = False
        for s in range(-max_span, max_span + 1):
            qx = int(round(px + nx * s))
            qy = int(round(py + ny * s))
            ink = (0 <= qx < w and 0 <= qy < h and binary[qy, qx] > 0)
            if ink and not in_run:
                runs += 1
                in_run = True
            elif not ink:
                in_run = False
        counts.append(runs)
    return counts


def detect_windows(walls: Sequence[Segment], binary: np.ndarray,
                   cfg: DetectConfig) -> List[Window]:
    """
    Windows are drawn as 2–3 thin parallel lines across a wall opening.

    For each wall we sample the ink profile perpendicular to it. A solid wall
    shows one run; a window symbol shows 2–3 runs (the glazing lines). The
    stretch of wall where that happens is the window.
    """
    if not cfg.detect_windows or not walls:
        return []

    windows: List[Window] = []
    for wall in walls:
        if wall.length < cfg.window_min_length_px:
            continue

        dx, dy = wall.x2 - wall.x1, wall.y2 - wall.y1
        norm = wall.length or 1.0
        ux, uy = dx / norm, dy / norm

        step = 4.0
        n = int(wall.length / step)
        if n < 4:
            continue

        multi: List[bool] = []
        for i in range(n + 1):
            t = i * step
            probe = Segment(wall.x1 + ux * t, wall.y1 + uy * t,
                            wall.x1 + ux * (t + 1.0), wall.y1 + uy * (t + 1.0))
            counts = _perpendicular_runs(binary, probe, max_span=26)
            # 2+ runs = glazing lines; 0 runs = a gap (door opening).
            multi.append(bool(counts) and float(np.median(counts)) >= 2.0)

        # Collect contiguous multi-run stretches.
        i = 0
        while i <= n:
            if not multi[i]:
                i += 1
                continue
            start = i
            while i <= n and multi[i]:
                i += 1
            end = i - 1
            span = (end - start) * step
            if span < cfg.window_min_length_px:
                continue
            # Ignore stretches that run to the very end of the wall.
            if start <= 1 or end >= n - 1:
                continue

            t0, t1 = start * step, end * step
            p1 = (wall.x1 + ux * t0, wall.y1 + uy * t0)
            p2 = (wall.x1 + ux * t1, wall.y1 + uy * t1)
            windows.append(Window(p1=p1, p2=p2,
                                  thickness=wall.thickness or 10.0))

    log.info("Windows: %d detected", len(windows))
    return windows


# --------------------------------------------------------------------------- #
# Room detection
# --------------------------------------------------------------------------- #
def detect_rooms(binary: np.ndarray, cfg: DetectConfig) -> List[Room]:
    """Find closed room contours in the wall mask."""
    if not cfg.detect_rooms:
        return []

    k = cfg.room_close_kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rooms: List[Room] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg.room_min_area_px:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.01 * peri, True)
        if len(approx) < 3:
            continue
        poly = [(float(p[0][0]), float(p[0][1])) for p in approx]
        rooms.append(Room(polygon=poly, area_px=polygon_area(poly)))

    rooms.sort(key=lambda r: r.area_px, reverse=True)
    log.info("Rooms: %d closed contours", len(rooms))
    return rooms


# --------------------------------------------------------------------------- #
# Optional vision-LLM labelling
# --------------------------------------------------------------------------- #
def _encode_image_png(binary: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", binary)
    if not ok:
        raise RuntimeError("Could not encode image for the vision model")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def vision_llm_label(binary: np.ndarray, cfg: DetectConfig,
                     rooms: List[Room]) -> Dict[str, object]:
    """
    Ask a vision LLM to label rooms and flag obvious detection problems.

    Returns a dict like {"rooms": [{"index": 0, "name": "Living Room"}], "notes": "..."}.
    Never raises: on any failure it logs and returns {}.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        log.info("Vision LLM skipped: ANTHROPIC_API_KEY not set")
        return {}
    try:
        import anthropic
    except ImportError:
        log.info("Vision LLM skipped: `anthropic` package not installed")
        return {}

    try:
        client = anthropic.Anthropic(api_key=api_key)
        b64 = _encode_image_png(binary)
        prompt = (
            "This is a binarised architectural floor plan. "
            "Identify the rooms in reading order (top-left to bottom-right) and "
            "give each a short English name (e.g. 'Living Room', 'Bedroom 1', "
            "'Kitchen', 'Bathroom', 'Hallway'). Also note any obvious problems "
            "with the drawing (missing walls, unclear symbols). "
            "Reply with STRICT JSON only: "
            '{"rooms": [{"index": 0, "name": "..."}], "notes": "..."}'
        )
        msg = client.messages.create(
            model=cfg.vision_llm_model,
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        text = text.strip().strip("`")
        if text.startswith("json"):
            text = text[4:]
        data = json.loads(text)
        log.info("Vision LLM labelled %d room(s)", len(data.get("rooms", [])))
        return data
    except Exception as exc:  # noqa: BLE001 - optional feature, never fatal
        log.warning("Vision LLM labelling failed: %s", exc)
        return {}


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def detect(binary: np.ndarray, gray: np.ndarray,
           cfg: Optional[DetectConfig] = None,
           texts: Optional[Sequence] = None) -> PlanModel:
    """
    Run all detectors and return a partially-filled PlanModel.

    `texts` (optional) are OCR results; when supplied, their boxes are blanked
    out first so glyphs are not mistaken for door arcs or window lines.
    """
    cfg = cfg or DetectConfig()
    h, w = binary.shape[:2]

    clean = _mask_text_regions(binary, texts or [])

    walls = detect_walls(clean, gray, cfg)
    doors = detect_doors(clean, cfg, walls)
    windows = detect_windows(walls, clean, cfg)
    rooms = detect_rooms(clean, cfg)

    model = PlanModel(
        segments=walls,
        doors=doors,
        windows=windows,
        rooms=rooms,
        image_size=(w, h),
    )

    if cfg.use_vision_llm and rooms:
        labels = vision_llm_label(binary, cfg, rooms)
        for item in labels.get("rooms", []) or []:
            try:
                idx = int(item.get("index", -1))
                if 0 <= idx < len(rooms):
                    rooms[idx].name = str(item.get("name", "")).strip()
            except (TypeError, ValueError):
                continue
        if labels.get("notes"):
            model.meta["vision_notes"] = labels["notes"]

    return model
