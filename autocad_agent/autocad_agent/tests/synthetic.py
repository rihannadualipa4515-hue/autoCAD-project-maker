"""
Synthetic floor-plan generator — used by the unit tests and for demos.

Draws a few realistic-looking plans (walls with thickness, door swings, window
symbols, room labels, dimension strings) so the pipeline can be exercised
without shipping copyrighted drawings.

Run directly to write sample images into `samples/`:

    python -m tests.synthetic
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

Point = Tuple[int, int]


# --------------------------------------------------------------------------- #
# Drawing primitives
# --------------------------------------------------------------------------- #
def _wall(img: np.ndarray, p1: Point, p2: Point, thickness: int = 8,
          color: int = 0) -> None:
    """Draw a wall as a filled thick line (double-line look)."""
    cv2.line(img, p1, p2, color, thickness, lineType=cv2.LINE_AA)


def _door(img: np.ndarray, hinge: Point, radius: int, start_deg: float,
          end_deg: float, thickness: int = 2) -> None:
    """Draw a door: swing arc + leaf line."""
    cv2.ellipse(img, hinge, (radius, radius), 0, start_deg, end_deg, 0, thickness,
                lineType=cv2.LINE_AA)
    a = math.radians(end_deg)
    leaf = (int(hinge[0] + radius * math.cos(a)),
            int(hinge[1] + radius * math.sin(a)))
    cv2.line(img, hinge, leaf, 0, thickness, lineType=cv2.LINE_AA)


def _window(img: np.ndarray, p1: Point, p2: Point, thickness: int = 8) -> None:
    """
    Draw a window the way real plans do: a gap in the wall filled with three
    thin parallel glazing lines.
    """
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / norm, dx / norm

    # 1) Erase the wall across the opening (white gap).
    gap = int(thickness * 1.6)
    quad = np.array([
        [p1[0] + nx * gap, p1[1] + ny * gap],
        [p2[0] + nx * gap, p2[1] + ny * gap],
        [p2[0] - nx * gap, p2[1] - ny * gap],
        [p1[0] - nx * gap, p1[1] - ny * gap],
    ], dtype=np.int32)
    cv2.fillPoly(img, [quad], 255)

    # 2) Three thin glazing lines across the gap.
    for off in (-thickness / 2, 0, thickness / 2):
        a = (int(p1[0] + nx * off), int(p1[1] + ny * off))
        b = (int(p2[0] + nx * off), int(p2[1] + ny * off))
        cv2.line(img, a, b, 0, 2, lineType=cv2.LINE_AA)

    # 3) Short jamb ticks at both ends of the opening.
    for p in (p1, p2):
        a = (int(p[0] + nx * gap), int(p[1] + ny * gap))
        b = (int(p[0] - nx * gap), int(p[1] - ny * gap))
        cv2.line(img, a, b, 0, 2, lineType=cv2.LINE_AA)


def _label(img: np.ndarray, text: str, center: Point, scale: float = 0.6) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    org = (int(center[0] - tw / 2), int(center[1] + th / 2))
    cv2.putText(img, text, org, font, scale, 0, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Plan 1 — simple two-room apartment
# --------------------------------------------------------------------------- #
def plan_simple(width: int = 900, height: int = 700) -> np.ndarray:
    img = np.full((height, width), 255, dtype=np.uint8)
    t = 10
    m = 60

    # Outer shell
    _wall(img, (m, m), (width - m, m), t)
    _wall(img, (width - m, m), (width - m, height - m), t)
    _wall(img, (width - m, height - m), (m, height - m), t)
    _wall(img, (m, height - m), (m, m), t)

    # Internal partition (vertical) with a door gap
    mid = width // 2
    _wall(img, (mid, m), (mid, 300), t)
    _wall(img, (mid, 400), (mid, height - m), t)
    _door(img, (mid, 400), 100, 180, 270)

    # Window on the top wall
    _window(img, (200, m), (380, m), t)
    _window(img, (width - 380, m), (width - 200, m), t)

    _label(img, "LIVING ROOM", (mid // 2 + 30, height // 2))
    _label(img, "BEDROOM", (mid + (width - mid) // 2, height // 2))
    _label(img, "3600", (mid // 2 + 30, m + 40), 0.5)
    _label(img, "4200", (width - 90, height // 2), 0.5)
    return img


# --------------------------------------------------------------------------- #
# Plan 2 — three rooms + corridor
# --------------------------------------------------------------------------- #
def plan_three_rooms(width: int = 1000, height: int = 800) -> np.ndarray:
    img = np.full((height, width), 255, dtype=np.uint8)
    t = 9
    m = 50

    _wall(img, (m, m), (width - m, m), t)
    _wall(img, (width - m, m), (width - m, height - m), t)
    _wall(img, (width - m, height - m), (m, height - m), t)
    _wall(img, (m, height - m), (m, m), t)

    # Corridor walls
    _wall(img, (m, 300), (width - m, 300), t)
    _wall(img, (m, 420), (width - m, 420), t)

    # Vertical partitions
    for x in (350, 680):
        _wall(img, (x, m), (x, 300), t)
        _wall(img, (x, 420), (x, height - m), t)

    # Doors into the corridor
    _door(img, (200, 300), 90, 0, 90)
    _door(img, (500, 300), 90, 0, 90)
    _door(img, (820, 300), 90, 0, 90)

    _window(img, (120, m), (280, m), t)
    _window(img, (720, m), (880, m), t)
    _window(img, (120, height - m), (280, height - m), t)

    _label(img, "BEDROOM 1", (200, 170))
    _label(img, "BEDROOM 2", (515, 170))
    _label(img, "KITCHEN", (840, 170))
    _label(img, "HALL", (500, 360), 0.5)
    _label(img, "LIVING", (200, 610))
    _label(img, "BATH", (515, 610))
    _label(img, "STORE", (840, 610))
    return img


# --------------------------------------------------------------------------- #
# Plan 3 — rotated + noisy (edge-case test)
# --------------------------------------------------------------------------- #
def plan_rotated(width: int = 900, height: int = 700, angle: float = 4.0,
                 noise: float = 6.0) -> np.ndarray:
    base = plan_simple(width, height)
    h, w = base.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(base, m, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if noise > 0:
        gauss = np.random.normal(0, noise, rotated.shape).astype(np.int16)
        rotated = np.clip(rotated.astype(np.int16) + gauss, 0, 255).astype(np.uint8)
    return rotated


# --------------------------------------------------------------------------- #
# Plan 4 — hand-drawn sketch look (wobbly lines)
# --------------------------------------------------------------------------- #
def plan_sketch(width: int = 800, height: int = 600) -> np.ndarray:
    img = np.full((height, width), 255, dtype=np.uint8)
    rng = np.random.default_rng(7)

    def wobbly(p1: Point, p2: Point, thickness: int = 4) -> None:
        n = 12
        pts: List[Point] = []
        for i in range(n + 1):
            t = i / n
            x = p1[0] + (p2[0] - p1[0]) * t + rng.normal(0, 1.6)
            y = p1[1] + (p2[1] - p1[1]) * t + rng.normal(0, 1.6)
            pts.append((int(x), int(y)))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, 0, thickness, lineType=cv2.LINE_AA)

    m = 70
    wobbly((m, m), (width - m, m))
    wobbly((width - m, m), (width - m, height - m))
    wobbly((width - m, height - m), (m, height - m))
    wobbly((m, height - m), (m, m))
    wobbly((width // 2, m), (width // 2, height - m))
    _label(img, "ROOM A", (width // 4, height // 2))
    _label(img, "ROOM B", (3 * width // 4, height // 2))
    return img


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def generate_all(out_dir: str | Path = "samples") -> List[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plans = {
        "plan_simple.png": plan_simple(),
        "plan_three_rooms.png": plan_three_rooms(),
        "plan_rotated.png": plan_rotated(),
        "plan_sketch.png": plan_sketch(),
    }
    paths: List[Path] = []
    for name, img in plans.items():
        p = out / name
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


if __name__ == "__main__":
    for p in generate_all():
        print(f"wrote {p}")
