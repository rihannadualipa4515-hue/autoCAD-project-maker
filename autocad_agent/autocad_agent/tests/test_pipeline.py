"""
Unit tests for the AutoCAD Agent.

Run with:
    pytest -q
    pytest -q --cov=autocad_agent      # with coverage

The tests use synthetic plans (tests/synthetic.py) so no external assets are
needed, and they never require Tesseract, EasyOCR or the ODA converter.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pytest

from autocad_agent.config import Config
from autocad_agent.modules import cad_writer, cleanup, detect, ocr, preprocess, scale
from autocad_agent.modules.model import PlanModel, Segment, polygon_area
from autocad_agent.tests import synthetic


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def simple_plan(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("plans")
    p = d / "simple.png"
    cv2.imwrite(str(p), synthetic.plan_simple())
    return p


@pytest.fixture(scope="module")
def three_room_plan(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("plans")
    p = d / "three.png"
    cv2.imwrite(str(p), synthetic.plan_three_rooms())
    return p


@pytest.fixture(scope="module")
def preprocessed(simple_plan):
    return preprocess.preprocess(simple_plan, Config().preprocess)


# --------------------------------------------------------------------------- #
# model.py
# --------------------------------------------------------------------------- #
def test_segment_geometry():
    s = Segment(0, 0, 3, 4)
    assert s.length == pytest.approx(5.0)
    assert s.angle_deg == pytest.approx(53.13, abs=0.01)
    assert s.midpoint == (1.5, 2.0)
    assert s.distance_to_point(0, 5) == pytest.approx(3.0)


def test_segment_reverse():
    s = Segment(1, 2, 3, 4)
    r = s.reversed()
    assert (r.x1, r.y1, r.x2, r.y2) == (3, 4, 1, 2)


def test_polygon_area():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert polygon_area(square) == pytest.approx(100.0)


def test_to_cad_flips_y():
    m = PlanModel(image_size=(100, 200), mm_per_px=2.0)
    # Pixel (10, 20) with height 200 -> CAD (20, 360)
    assert m.to_cad(10, 20) == pytest.approx((20.0, 360.0))


# --------------------------------------------------------------------------- #
# preprocess.py
# --------------------------------------------------------------------------- #
def test_preprocess_produces_binary(preprocessed):
    assert preprocessed.binary.ndim == 2
    assert preprocessed.binary.dtype == np.uint8
    ink = np.count_nonzero(preprocessed.binary) / preprocessed.binary.size
    assert 0.001 < ink < 0.5, f"unexpected ink ratio {ink}"


def test_preprocess_rejects_unknown_format(tmp_path):
    bad = tmp_path / "x.xyz"
    bad.write_text("nope")
    with pytest.raises(ValueError):
        preprocess.preprocess(bad, Config().preprocess)


def test_preprocess_missing_file():
    with pytest.raises(FileNotFoundError):
        preprocess.preprocess("does/not/exist.png", Config().preprocess)


def test_deskew_recovers_rotation():
    img = synthetic.plan_rotated(angle=5.0, noise=0.0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    angle = preprocess.estimate_skew(gray, 15.0)
    assert abs(angle) > 1.0, "should detect a real rotation"
    assert abs(angle) < 15.0


# --------------------------------------------------------------------------- #
# detect.py
# --------------------------------------------------------------------------- #
def test_detect_walls_found(preprocessed):
    m = detect.detect(preprocessed.binary, preprocessed.gray, Config().detect)
    assert len(m.walls()) >= 4, "a simple plan has at least 4 walls"


def test_walls_are_orthogonal(preprocessed):
    m = detect.detect(preprocessed.binary, preprocessed.gray, Config().detect)
    for w in m.walls():
        a = w.angle_deg
        assert min(abs(a), abs(a - 90), abs(a - 180)) < 1.0, \
            f"wall not snapped to an axis: {a}"


def test_detect_doors(preprocessed):
    m = detect.detect(preprocessed.binary, preprocessed.gray, Config().detect)
    assert len(m.doors) >= 1, "the simple plan has one door"


def test_detect_windows(preprocessed):
    m = detect.detect(preprocessed.binary, preprocessed.gray, Config().detect)
    assert len(m.windows) >= 1, "the simple plan has two windows"


def test_detect_rooms(preprocessed):
    m = detect.detect(preprocessed.binary, preprocessed.gray, Config().detect)
    assert len(m.rooms) >= 2, "the simple plan has two rooms"


def test_merge_collinear():
    a = Segment(0, 0, 100, 0)
    b = Segment(105, 0, 200, 0)      # 5 px gap, same line
    merged = detect.merge_collinear([a, b], angle_tol=2.0, gap_px=10)
    assert len(merged) == 1
    assert merged[0].length == pytest.approx(200.0, abs=1.0)


def test_merge_keeps_parallel_separate():
    a = Segment(0, 0, 100, 0)
    b = Segment(0, 50, 100, 50)      # parallel but 50 px away
    merged = detect.merge_collinear([a, b], angle_tol=2.0, gap_px=10)
    assert len(merged) == 2


def test_snap_to_orthogonal():
    s = Segment(0, 0, 100, 1.5)      # ~0.86 degrees off horizontal
    snapped = detect.snap_to_orthogonal(s, 3.0)
    assert snapped.y1 == pytest.approx(snapped.y2)
    assert snapped.angle_deg == pytest.approx(0.0, abs=0.01)


def test_dedupe_parallel():
    a = Segment(0, 0, 100, 0)
    b = Segment(0, 3, 100, 3)        # same wall, 3 px offset
    kept = detect.dedupe_parallel([a, b], offset_tol=5.0)
    assert len(kept) == 1


# --------------------------------------------------------------------------- #
# ocr.py
# --------------------------------------------------------------------------- #
def test_parse_dimension_mm():
    assert ocr.parse_dimension_mm("3600") == pytest.approx(3600.0)
    assert ocr.parse_dimension_mm("3600 mm") == pytest.approx(3600.0)
    assert ocr.parse_dimension_mm("3.60 m") == pytest.approx(3600.0)
    assert ocr.parse_dimension_mm("3,60 m") == pytest.approx(3600.0)
    assert ocr.parse_dimension_mm("120 cm") == pytest.approx(1200.0)
    assert ocr.parse_dimension_mm("12'-6\"") == pytest.approx(3810.0, abs=1.0)
    assert ocr.parse_dimension_mm("hello") is None
    assert ocr.parse_dimension_mm("") is None


def test_classify_text():
    assert ocr._classify("3600") == "dimension"
    assert ocr._classify("3.60 m") == "dimension"
    assert ocr._classify("LIVING ROOM") == "label"
    assert ocr._classify("12'-6\"") == "dimension"


def test_merge_words():
    from autocad_agent.modules.model import TextItem
    items = [
        TextItem("LIVING", 100, 100, 60, 20, 0.9),
        TextItem("ROOM", 165, 100, 50, 20, 0.9),
    ]
    merged = ocr._merge_words(items)
    assert len(merged) == 1
    assert merged[0].text == "LIVING ROOM"


# --------------------------------------------------------------------------- #
# scale.py
# --------------------------------------------------------------------------- #
def test_parse_scale_string():
    assert scale.parse_scale_string("1:100") == pytest.approx(100.0)
    assert scale.parse_scale_string("1/50") == pytest.approx(50.0)
    assert scale.parse_scale_string("200") == pytest.approx(200.0)
    assert scale.parse_scale_string("garbage") is None


def test_calibrate_user_reference():
    m = PlanModel(image_size=(1000, 800))
    cfg = scale.ScaleConfig(reference_length_mm=5000.0, reference_pixels=250.0)
    scale.calibrate(m, cfg)
    assert m.mm_per_px == pytest.approx(20.0)
    assert m.scale_method == "user_reference"
    assert m.scale_confidence == pytest.approx(1.0)


def test_calibrate_from_dimensions():
    from autocad_agent.modules.model import TextItem
    m = PlanModel(image_size=(1000, 800))
    m.segments = [Segment(100, 100, 400, 100)]        # 300 px wall
    m.texts = [TextItem("6000", 200, 80, 40, 20, 0.9, kind="dimension")]
    scale.calibrate(m, scale.ScaleConfig())
    assert m.mm_per_px == pytest.approx(20.0, rel=0.01)
    assert m.scale_method == "dimension_text"


def test_calibrate_falls_back_to_scale_string():
    m = PlanModel(image_size=(1000, 800))
    scale.calibrate(m, scale.ScaleConfig(default_scale="1:100"))
    assert m.scale_method.startswith("scale_string")
    assert m.mm_per_px > 0


# --------------------------------------------------------------------------- #
# cleanup.py
# --------------------------------------------------------------------------- #
def test_remove_short():
    segs = [Segment(0, 0, 100, 0), Segment(0, 0, 3, 0)]
    kept = cleanup.remove_short(segs, 10.0)
    assert len(kept) == 1


def test_remove_duplicates():
    a = Segment(0, 0, 100, 0)
    b = Segment(0, 0, 100, 0)
    c = Segment(100, 0, 0, 0)        # reversed duplicate
    kept = cleanup.remove_duplicates([a, b, c], 1.0)
    assert len(kept) == 1


def test_snap_endpoints_joins_corners():
    a = Segment(0, 0, 100, 0)
    b = Segment(102, 2, 102, 100)    # corner 2.8 px away
    snapped = cleanup.snap_endpoints([a, b], 5.0)
    assert math.hypot(snapped[0].x2 - snapped[1].x1,
                      snapped[0].y2 - snapped[1].y1) < 0.01


def test_join_polylines():
    # Collinear runs chain into one polyline.
    segs = [Segment(0, 0, 100, 0), Segment(100, 0, 200, 0)]
    chains = cleanup.join_polylines(segs, angle_tol=10.0)
    assert len(chains) == 1
    assert len(chains[0]) == 3


def test_join_polylines_keeps_corners_separate():
    # A 90-degree corner must NOT be flattened into one straight run: walls
    # stay as separate straight segments, which is what CAD wants.
    segs = [Segment(0, 0, 100, 0), Segment(100, 0, 100, 100)]
    chains = cleanup.join_polylines(segs, angle_tol=10.0)
    assert len(chains) == 2


# --------------------------------------------------------------------------- #
# cad_writer.py
# --------------------------------------------------------------------------- #
def _sample_model() -> PlanModel:
    m = PlanModel(image_size=(1000, 800), mm_per_px=10.0)
    m.segments = [
        Segment(100, 100, 900, 100, thickness=10),
        Segment(900, 100, 900, 700, thickness=10),
        Segment(900, 700, 100, 700, thickness=10),
        Segment(100, 700, 100, 100, thickness=10),
    ]
    from autocad_agent.modules.model import Door, Room, TextItem, Window
    m.doors = [Door(hinge=(500, 100), leaf_end=(600, 100), radius=100,
                    start_deg=0, end_deg=90, width_px=100)]
    m.windows = [Window(p1=(200, 100), p2=(350, 100), thickness=10)]
    m.rooms = [Room(polygon=[(100, 100), (900, 100), (900, 700), (100, 700)],
                    name="LIVING ROOM", area_px=480000)]
    m.texts = [TextItem("LIVING ROOM", 400, 380, 200, 40, 0.9)]
    return m


def test_build_document_layers():
    doc = cad_writer.build_document(_sample_model(), Config().cad)
    names = {l.dxf.name for l in doc.layers}
    for required in ("WALLS", "DOORS", "WINDOWS", "DIMENSIONS", "TEXT",
                     "FURNITURE", "AXES"):
        assert required in names, f"missing layer {required}"


def test_build_document_units():
    doc = cad_writer.build_document(_sample_model(), Config().cad)
    assert doc.header["$INSUNITS"] == 4          # millimetres


def test_build_document_entities():
    doc = cad_writer.build_document(_sample_model(), Config().cad)
    types = {e.dxftype() for e in doc.modelspace()}
    assert "LWPOLYLINE" in types, "walls must be polylines"
    assert "INSERT" in types, "doors/windows must be block inserts"
    assert "TEXT" in types
    assert "DIMENSION" in types


def test_build_document_blocks():
    doc = cad_writer.build_document(_sample_model(), Config().cad)
    assert "DOOR" in doc.blocks
    assert "WINDOW" in doc.blocks


def test_write_dxf_roundtrip(tmp_path):
    out = tmp_path / "plan.dxf"
    cad_writer.write_dxf(_sample_model(), out, Config().cad)
    assert out.exists() and out.stat().st_size > 1000

    doc = ezdxf.readfile(str(out))
    assert doc.dxfversion == "AC1024"            # R2010
    assert len(doc.modelspace()) > 0


def test_wall_rectangle_geometry():
    corners = cad_writer._wall_rectangle((0, 0), (100, 0), 20)
    assert len(corners) == 4
    ys = sorted({round(c[1], 6) for c in corners})
    assert ys == [-10.0, 10.0]


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def test_pipeline_end_to_end(simple_plan, tmp_path):
    from autocad_agent.pipeline import run_pipeline
    out = tmp_path / "e2e.dxf"
    result = run_pipeline(simple_plan, out, Config(), make_preview=False)
    assert result.ok, result.error
    assert out.exists()
    assert result.model is not None
    assert len(result.model.walls()) >= 4

    doc = ezdxf.readfile(str(out))
    assert len(doc.modelspace()) > 0


def test_pipeline_handles_rotated(three_room_plan, tmp_path):
    from autocad_agent.pipeline import run_pipeline
    out = tmp_path / "rot.dxf"
    result = run_pipeline(three_room_plan, out, Config(), make_preview=False)
    assert result.ok, result.error
    assert len(result.model.walls()) >= 4


def test_pipeline_reports_bad_input(tmp_path):
    from autocad_agent.pipeline import run_pipeline
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    result = run_pipeline(bad, tmp_path / "x.dxf", Config(), make_preview=False)
    assert not result.ok
    assert result.error
