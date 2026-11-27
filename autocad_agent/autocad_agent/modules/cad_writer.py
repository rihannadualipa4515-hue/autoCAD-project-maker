"""
Step 6 — CAD generation.

Writes a real, fully editable DXF (AutoCAD 2010 / R2010) with `ezdxf`:

* **Layers** — WALLS, DOORS, WINDOWS, DIMENSIONS, TEXT, FURNITURE, AXES with
  ACI colours and lineweights.
* **Walls** — closed LWPOLYLINE rectangles (true double-line walls with
  thickness), plus optional centre lines on AXES.
* **Doors** — a reusable `DOOR` BLOCK (arc + leaf line) inserted per door, with
  a direct ARC + LINE fallback for non-90° swings.
* **Windows** — a reusable `WINDOW` BLOCK (three parallel lines) inserted per
  window.
* **Text** — room names as TEXT entities.
* **Dimensions** — real DIMENSION entities with a configured dimstyle.
* **Units** — $INSUNITS = 4 (millimetres).

Every coordinate goes through `PlanModel.to_cad()`, which converts pixels to
millimetres and flips the Y axis (image origin top-left -> CAD origin
bottom-left).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import ezdxf
from ezdxf import units as ezdxf_units

from ..config import CADConfig
from .model import Arc, Door, PlanModel, Room, Segment, TextItem, Window

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Layer table: name -> (ACI colour, lineweight in 1/100 mm, linetype)
# --------------------------------------------------------------------------- #
LAYERS: Dict[str, Tuple[int, int, str]] = {
    "WALLS":      (7,   50, "CONTINUOUS"),   # white/black, 0.50 mm
    "DOORS":      (3,   25, "CONTINUOUS"),   # green, 0.25 mm
    "WINDOWS":    (5,   25, "CONTINUOUS"),   # blue, 0.25 mm
    "DIMENSIONS": (1,   18, "CONTINUOUS"),   # red, 0.18 mm
    "TEXT":       (2,   18, "CONTINUOUS"),   # yellow, 0.18 mm
    "FURNITURE":  (8,   18, "CONTINUOUS"),   # grey, 0.18 mm
    "AXES":       (6,   13, "DASHED"),       # magenta, 0.13 mm
}


def _setup_layers(doc: ezdxf.document.Drawing) -> None:
    """Create (or update) every layer the writer uses."""
    for name, (color, lw, ltype) in LAYERS.items():
        if name in doc.layers:
            layer = doc.layers.get(name)
        else:
            layer = doc.layers.add(name)
        layer.color = color
        layer.dxf.lineweight = lw
        try:
            layer.dxf.linetype = ltype
        except Exception:  # noqa: BLE001 - linetype may be missing in a bare doc
            layer.dxf.linetype = "CONTINUOUS"


def _setup_dimstyle(doc: ezdxf.document.Drawing, cfg: CADConfig) -> str:
    """Create a millimetre dimstyle named 'PLAN' and return its name."""
    name = "PLAN"
    if name in doc.dimstyles:
        dimstyle = doc.dimstyles.get(name)
    else:
        dimstyle = doc.dimstyles.add(name)
    dimstyle.dxf.dimtxt = cfg.dimension_text_height_mm
    dimstyle.dxf.dimasz = cfg.dimension_text_height_mm * 0.8   # arrow size
    dimstyle.dxf.dimexe = cfg.dimension_text_height_mm * 0.6   # extension line
    dimstyle.dxf.dimexo = cfg.dimension_text_height_mm * 0.4   # extension offset
    dimstyle.dxf.dimgap = cfg.dimension_text_height_mm * 0.3
    dimstyle.dxf.dimdec = 0                                    # no decimals
    dimstyle.dxf.dimlunit = 2                                  # decimal
    dimstyle.dxf.dimtad = 1                                    # text above line
    dimstyle.dxf.dimtih = 0
    dimstyle.dxf.dimtoh = 0
    return name


# --------------------------------------------------------------------------- #
# Block definitions
# --------------------------------------------------------------------------- #
def _define_door_block(doc: ezdxf.document.Drawing, name: str) -> None:
    """
    Unit door block: hinge at (0,0), leaf along +X of length 1, swing arc from
    0° to 90°. Insert with scale = door width and rotation = hinge angle.
    """
    if name in doc.blocks:
        return
    blk = doc.blocks.new(name=name)
    blk.add_line((0, 0), (1, 0), dxfattribs={"layer": "DOORS"})
    blk.add_arc(center=(0, 0), radius=1.0, start_angle=0.0, end_angle=90.0,
                dxfattribs={"layer": "DOORS"})


def _define_window_block(doc: ezdxf.document.Drawing, name: str) -> None:
    """
    Unit window block: three parallel lines along +X, spanning y = -0.5..0.5.
    Insert with xscale = length, yscale = wall thickness.
    """
    if name in doc.blocks:
        return
    blk = doc.blocks.new(name=name)
    for y in (-0.5, 0.0, 0.5):
        blk.add_line((0, y), (1, y), dxfattribs={"layer": "WINDOWS"})


# --------------------------------------------------------------------------- #
# Entity writers
# --------------------------------------------------------------------------- #
def _wall_rectangle(p1: Tuple[float, float], p2: Tuple[float, float],
                    thickness: float) -> List[Tuple[float, float]]:
    """Build the 4 corners of a wall slab from its centre line."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return []
    ux, uy = dx / norm, dy / norm
    nx, ny = -uy * thickness / 2.0, ux * thickness / 2.0
    return [
        (p1[0] + nx, p1[1] + ny),
        (p2[0] + nx, p2[1] + ny),
        (p2[0] - nx, p2[1] - ny),
        (p1[0] - nx, p1[1] - ny),
    ]


def write_walls(msp, model: PlanModel, cfg: CADConfig) -> int:
    """Emit every wall as a closed LWPOLYLINE slab (+ optional centre line)."""
    count = 0
    default_t = cfg.wall_thickness_mm
    for seg in model.walls():
        p1 = model.to_cad(seg.x1, seg.y1)
        p2 = model.to_cad(seg.x2, seg.y2)
        length_mm = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length_mm < 1.0:
            continue

        thickness = model.length_mm(seg.thickness) if seg.thickness > 0 else default_t
        # Clamp to something architecturally plausible.
        thickness = max(60.0, min(thickness, 600.0))

        corners = _wall_rectangle(p1, p2, thickness)
        if corners:
            msp.add_lwpolyline(corners, close=True,
                               dxfattribs={"layer": "WALLS"})
            count += 1

        if cfg.add_axes:
            msp.add_line(p1, p2, dxfattribs={"layer": "AXES"})
    log.info("Wrote %d wall slab(s)", count)
    return count


def write_doors(msp, model: PlanModel, cfg: CADConfig) -> int:
    """Emit door symbols as block inserts (or direct ARC + LINE)."""
    count = 0
    for door in model.doors:
        hinge = model.to_cad(*door.hinge)
        radius_mm = model.length_mm(door.radius)
        if radius_mm < 50.0:
            continue

        sweep = (door.end_deg - door.start_deg) % 360.0
        if 75.0 <= sweep <= 105.0:
            # Standard 90° swing -> reusable block.
            msp.add_blockref(
                cfg.door_block_name, hinge,
                dxfattribs={
                    "layer": "DOORS",
                    "xscale": radius_mm,
                    "yscale": radius_mm,
                    "rotation": door.start_deg,
                },
            )
        else:
            # Non-standard swing -> explicit entities.
            msp.add_arc(center=hinge, radius=radius_mm,
                        start_angle=door.start_deg, end_angle=door.end_deg,
                        dxfattribs={"layer": "DOORS"})
            leaf = model.to_cad(*door.leaf_end)
            msp.add_line(hinge, leaf, dxfattribs={"layer": "DOORS"})
        count += 1
    log.info("Wrote %d door(s)", count)
    return count


def write_windows(msp, model: PlanModel, cfg: CADConfig) -> int:
    """Emit window symbols as block inserts."""
    count = 0
    for win in model.windows:
        p1 = model.to_cad(*win.p1)
        p2 = model.to_cad(*win.p2)
        length_mm = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length_mm < 100.0:
            continue
        thickness_mm = model.length_mm(win.thickness) if win.thickness else 100.0
        thickness_mm = max(40.0, min(thickness_mm, 400.0))
        angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
        msp.add_blockref(
            cfg.window_block_name, p1,
            dxfattribs={
                "layer": "WINDOWS",
                "xscale": length_mm,
                "yscale": thickness_mm,
                "rotation": angle,
            },
        )
        count += 1
    log.info("Wrote %d window(s)", count)
    return count


def write_texts(msp, model: PlanModel, cfg: CADConfig) -> int:
    """Emit room names and other labels as TEXT entities."""
    count = 0
    height = cfg.text_height_mm

    # Room names first (centred in the room).
    for room in model.rooms:
        if not room.name:
            continue
        cx, cy = model.to_cad(*room.centroid)
        msp.add_text(
            room.name,
            dxfattribs={"layer": "TEXT", "height": height, "insert": (cx, cy)},
        ).set_placement((cx, cy), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
        count += 1

    # Then every recognised label that is not a dimension value.
    for item in model.texts:
        if item.kind == "dimension":
            continue
        if not item.text.strip():
            continue
        x, y = model.to_cad(*item.center)
        msp.add_text(
            item.text,
            dxfattribs={"layer": "TEXT", "height": height, "insert": (x, y)},
        ).set_placement((x, y), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
        count += 1

    log.info("Wrote %d text entity/ies", count)
    return count


def write_dimensions(msp, model: PlanModel, cfg: CADConfig,
                     dimstyle: str) -> int:
    """
    Emit DIMENSION entities for the longest walls.

    Only the longest N walls are dimensioned — dimensioning every short stub
    would make the drawing unreadable.
    """
    if not cfg.add_dimensions:
        return 0

    walls = sorted(model.walls(), key=lambda s: s.length, reverse=True)
    limit = min(len(walls), 12)
    count = 0
    offset = cfg.dimension_text_height_mm * 3.0

    for seg in walls[:limit]:
        p1 = model.to_cad(seg.x1, seg.y1)
        p2 = model.to_cad(seg.x2, seg.y2)
        length_mm = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length_mm < 300.0:
            continue

        horizontal = abs(p2[0] - p1[0]) >= abs(p2[1] - p1[1])
        if horizontal:
            base = (min(p1[0], p2[0]), min(p1[1], p2[1]) - offset)
            angle = 0
        else:
            base = (min(p1[0], p2[0]) - offset, min(p1[1], p2[1]))
            angle = 90

        try:
            dim = msp.add_linear_dim(
                base=base, p1=p1, p2=p2, angle=angle,
                dimstyle=dimstyle,
                dxfattribs={"layer": "DIMENSIONS"},
            )
            dim.render()
            count += 1
        except Exception as exc:  # noqa: BLE001 - never fail the whole export
            log.debug("Dimension skipped: %s", exc)

    log.info("Wrote %d dimension(s)", count)
    return count


def write_rooms(msp, model: PlanModel) -> int:
    """Draw room outlines on FURNITURE (light reference geometry)."""
    count = 0
    for room in model.rooms:
        pts = [model.to_cad(x, y) for x, y in room.polygon]
        if len(pts) < 3:
            continue
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "FURNITURE"})
        count += 1
    return count


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def build_document(model: PlanModel, cfg: Optional[CADConfig] = None
                   ) -> ezdxf.document.Drawing:
    """Create the in-memory DXF document (useful for tests and the GUI)."""
    cfg = cfg or CADConfig()

    doc = ezdxf.new(dxfversion=cfg.dxf_version, setup=True)
    doc.units = ezdxf_units.MM
    doc.header["$INSUNITS"] = cfg.insunits
    doc.header["$MEASUREMENT"] = 1          # metric
    doc.header["$LUNITS"] = 2                # decimal
    doc.header["$LUPREC"] = 0

    _setup_layers(doc)
    dimstyle = _setup_dimstyle(doc, cfg)
    _define_door_block(doc, cfg.door_block_name)
    _define_window_block(doc, cfg.window_block_name)

    msp = doc.modelspace()
    write_walls(msp, model, cfg)
    write_doors(msp, model, cfg)
    write_windows(msp, model, cfg)
    write_rooms(msp, model)
    write_texts(msp, model, cfg)
    write_dimensions(msp, model, cfg, dimstyle)

    return doc


def write_dxf(model: PlanModel, output_path: str | Path,
              cfg: Optional[CADConfig] = None) -> Path:
    """Build the document and save it to `output_path`."""
    cfg = cfg or CADConfig()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = build_document(model, cfg)
    doc.saveas(str(out))
    log.info("DXF written: %s (%.1f KB)", out, out.stat().st_size / 1024.0)
    return out
