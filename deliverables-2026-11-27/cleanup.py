"""
Step 5 — Geometry cleanup.

Turns the raw detector output into tidy CAD-ready geometry:

* drop tiny noise segments
* remove duplicate / near-duplicate segments
* snap nearby endpoints together (shared corners)
* close small gaps between collinear segments
* straighten walls that are *almost* horizontal/vertical
* join chains of segments into polylines (for LWPOLYLINE output)
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Sequence, Tuple

from ..config import CleanupConfig
from .detect import angle_between, merge_collinear, snap_to_orthogonal
from .model import PlanModel, Segment

log = logging.getLogger(__name__)


def remove_short(segments: Sequence[Segment], min_len: float) -> List[Segment]:
    kept = [s for s in segments if s.length >= min_len]
    log.debug("remove_short: %d -> %d", len(segments), len(kept))
    return kept


def remove_duplicates(segments: Sequence[Segment], tol: float) -> List[Segment]:
    """Drop segments whose endpoints coincide with an already-kept segment."""
    kept: List[Segment] = []
    for s in segments:
        dup = False
        for k in kept:
            same = (math.hypot(s.x1 - k.x1, s.y1 - k.y1) <= tol and
                    math.hypot(s.x2 - k.x2, s.y2 - k.y2) <= tol)
            flipped = (math.hypot(s.x1 - k.x2, s.y1 - k.y2) <= tol and
                       math.hypot(s.x2 - k.x1, s.y2 - k.y1) <= tol)
            if same or flipped:
                dup = True
                break
        if not dup:
            kept.append(s)
    log.debug("remove_duplicates: %d -> %d", len(segments), len(kept))
    return kept


def snap_endpoints(segments: Sequence[Segment], tol: float) -> List[Segment]:
    """
    Cluster endpoints within `tol` and move them to the cluster centroid.

    This makes corners meet exactly, which is what makes the DXF look clean.
    """
    if not segments:
        return []

    points: List[Tuple[float, float]] = []
    for s in segments:
        points.append((s.x1, s.y1))
        points.append((s.x2, s.y2))

    # Simple grid-based clustering.
    clusters: List[List[int]] = []
    assigned = [-1] * len(points)
    for i, (x, y) in enumerate(points):
        if assigned[i] != -1:
            continue
        members = [i]
        assigned[i] = len(clusters)
        for j in range(i + 1, len(points)):
            if assigned[j] != -1:
                continue
            if math.hypot(points[j][0] - x, points[j][1] - y) <= tol:
                members.append(j)
                assigned[j] = len(clusters)
        clusters.append(members)

    centroids: List[Tuple[float, float]] = []
    for members in clusters:
        cx = sum(points[m][0] for m in members) / len(members)
        cy = sum(points[m][1] for m in members) / len(members)
        centroids.append((cx, cy))

    out: List[Segment] = []
    for idx, s in enumerate(segments):
        c1 = centroids[assigned[idx * 2]]
        c2 = centroids[assigned[idx * 2 + 1]]
        out.append(Segment(c1[0], c1[1], c2[0], c2[1],
                           s.thickness, s.kind, s.confidence))
    log.debug("snap_endpoints: %d clusters", len(clusters))
    return out


def straighten(segments: Sequence[Segment], tol_deg: float) -> List[Segment]:
    """Snap near-axis walls exactly onto 0°/90°."""
    out = [snap_to_orthogonal(s, tol_deg) for s in segments]
    n = sum(1 for a, b in zip(segments, out)
            if (a.x1, a.y1, a.x2, a.y2) != (b.x1, b.y1, b.x2, b.y2))
    log.debug("straighten: %d segment(s) adjusted", n)
    return out


def close_gaps(segments: Sequence[Segment], gap_px: float,
               angle_tol: float = 3.0) -> List[Segment]:
    """Merge collinear segments separated by a small gap."""
    return merge_collinear(segments, angle_tol, gap_px)


def join_polylines(segments: Sequence[Segment],
                   angle_tol: float = 8.0) -> List[List[Tuple[float, float]]]:
    """
    Chain segments that share endpoints into polylines.

    Returns a list of point lists. Segments that don't chain stay as 2-point
    polylines (which the writer emits as LINE entities).
    """
    if not segments:
        return []

    # Build an adjacency map keyed by rounded endpoint.
    def key(p: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(p[0])), int(round(p[1])))

    remaining = list(range(len(segments)))
    used = [False] * len(segments)
    chains: List[List[Tuple[float, float]]] = []

    def neighbours(pt: Tuple[float, float]) -> List[int]:
        k = key(pt)
        out = []
        for i in remaining:
            if used[i]:
                continue
            s = segments[i]
            if key(s.p1) == k or key(s.p2) == k:
                out.append(i)
        return out

    for start in range(len(segments)):
        if used[start]:
            continue
        s = segments[start]
        used[start] = True
        chain = [s.p1, s.p2]

        # Extend forward from the tail.
        for direction in (1, -1):
            while True:
                tail = chain[-1] if direction == 1 else chain[0]
                cand = neighbours(tail)
                if not cand:
                    break
                # Prefer the straightest continuation.
                best_i, best_ang = None, 999.0
                prev = chain[-2] if direction == 1 else chain[1]
                ref = Segment(prev[0], prev[1], tail[0], tail[1])
                for i in cand:
                    c = segments[i]
                    other = c.p2 if key(c.p1) == key(tail) else c.p1
                    test = Segment(tail[0], tail[1], other[0], other[1])
                    ang = angle_between(ref, test)
                    if ang < best_ang:
                        best_ang, best_i = ang, i
                if best_i is None or best_ang > angle_tol:
                    break
                c = segments[best_i]
                other = c.p2 if key(c.p1) == key(tail) else c.p1
                used[best_i] = True
                if direction == 1:
                    chain.append(other)
                else:
                    chain.insert(0, other)

        chains.append(chain)

    log.debug("join_polylines: %d segment(s) -> %d chain(s)", len(segments), len(chains))
    return chains


def cleanup(model: PlanModel, cfg: CleanupConfig | None = None) -> PlanModel:
    """Run the full cleanup pass on the model's wall segments."""
    cfg = cfg or CleanupConfig()

    walls = model.walls()
    others = [s for s in model.segments if s.kind != "wall"]

    walls = remove_short(walls, cfg.min_segment_length_px)
    walls = remove_duplicates(walls, cfg.duplicate_tolerance_px)
    walls = straighten(walls, cfg.straighten_tolerance_deg)
    walls = close_gaps(walls, cfg.gap_close_px)
    walls = snap_endpoints(walls, cfg.endpoint_snap_px)
    walls = remove_duplicates(walls, cfg.duplicate_tolerance_px)

    model.segments = walls + others

    if cfg.join_into_polylines:
        model.meta["wall_chains"] = join_polylines(
            walls, cfg.polyline_angle_tolerance_deg)

    log.info("Cleanup: %d wall segment(s) kept", len(walls))
    return model
