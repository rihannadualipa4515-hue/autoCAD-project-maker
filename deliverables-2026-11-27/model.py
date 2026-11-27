"""
Shared data model for the AutoCAD Agent pipeline.

Every stage of the pipeline speaks in these small, serialisable dataclasses so
that modules stay decoupled: `detect` produces them, `cleanup` refines them and
`cad_writer` turns them into DXF entities.

All coordinates in this module are in **pixel space of the (deskewed) source
image**, with the origin at the top-left corner and Y growing downwards — the
same convention OpenCV uses. The conversion to CAD millimetres (Y flipped) is
done once, in `cad_writer`, via `PlanModel.to_cad()`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


# --------------------------------------------------------------------------- #
# Primitive geometry
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    """A straight line segment in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    thickness: float = 0.0          # estimated wall thickness in pixels
    kind: str = "wall"              # wall | window | door | axis | furniture
    confidence: float = 1.0

    # -- derived properties ------------------------------------------------- #
    @property
    def p1(self) -> Point:
        return (self.x1, self.y1)

    @property
    def p2(self) -> Point:
        return (self.x2, self.y2)

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def angle_deg(self) -> float:
        """Angle in degrees, normalised to [0, 180)."""
        a = math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1))
        return a % 180.0

    @property
    def midpoint(self) -> Point:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def reversed(self) -> "Segment":
        return Segment(self.x2, self.y2, self.x1, self.y1,
                       self.thickness, self.kind, self.confidence)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def distance_to_point(self, px: float, py: float) -> float:
        """Perpendicular distance from a point to the infinite line."""
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        norm = math.hypot(dx, dy)
        if norm < 1e-9:
            return math.hypot(px - self.x1, py - self.y1)
        return abs(dy * (px - self.x1) - dx * (py - self.y1)) / norm


@dataclass
class Arc:
    """A circular arc (used for door swings and curved walls)."""

    cx: float
    cy: float
    radius: float
    start_deg: float
    end_deg: float
    kind: str = "door_arc"

    @property
    def sweep_deg(self) -> float:
        s = (self.end_deg - self.start_deg) % 360.0
        return s if s > 0 else 360.0


@dataclass
class Door:
    """A door symbol: a hinge point, a leaf line and a swing arc."""

    hinge: Point
    leaf_end: Point
    radius: float
    start_deg: float
    end_deg: float
    width_px: float = 0.0


@dataclass
class Window:
    """A window symbol: a run of parallel thin lines inside a wall opening."""

    p1: Point
    p2: Point
    thickness: float = 0.0


@dataclass
class Room:
    """A closed room contour."""

    polygon: List[Point]
    name: str = ""
    area_px: float = 0.0

    @property
    def centroid(self) -> Point:
        if not self.polygon:
            return (0.0, 0.0)
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))


@dataclass
class TextItem:
    """A piece of recognised text with its bounding box."""

    text: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = 0.0
    kind: str = "label"             # label | dimension | number

    @property
    def center(self) -> Point:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


# --------------------------------------------------------------------------- #
# Whole-plan container
# --------------------------------------------------------------------------- #
@dataclass
class PlanModel:
    """Everything the pipeline knows about one drawing."""

    segments: List[Segment] = field(default_factory=list)
    arcs: List[Arc] = field(default_factory=list)
    doors: List[Door] = field(default_factory=list)
    windows: List[Window] = field(default_factory=list)
    rooms: List[Room] = field(default_factory=list)
    texts: List[TextItem] = field(default_factory=list)

    image_size: Tuple[int, int] = (0, 0)      # (width, height) in pixels
    mm_per_px: float = 1.0                    # scale factor, set by scale.py
    scale_method: str = "default"
    scale_confidence: float = 0.0

    meta: Dict[str, Any] = field(default_factory=dict)

    # -- coordinate conversion --------------------------------------------- #
    def to_cad(self, px: float, py: float) -> Point:
        """Pixel (top-left origin, Y down) -> CAD mm (bottom-left, Y up)."""
        _, h = self.image_size
        return (px * self.mm_per_px, (h - py) * self.mm_per_px)

    def length_mm(self, px_length: float) -> float:
        return px_length * self.mm_per_px

    # -- convenience -------------------------------------------------------- #
    def walls(self) -> List[Segment]:
        return [s for s in self.segments if s.kind == "wall"]

    def summary(self) -> Dict[str, Any]:
        return {
            "segments": len(self.segments),
            "walls": len(self.walls()),
            "doors": len(self.doors),
            "windows": len(self.windows),
            "rooms": len(self.rooms),
            "texts": len(self.texts),
            "mm_per_px": round(self.mm_per_px, 6),
            "scale_method": self.scale_method,
            "scale_confidence": round(self.scale_confidence, 3),
        }


def polygon_area(poly: Sequence[Point]) -> float:
    """Shoelace area of a polygon (absolute value)."""
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0
