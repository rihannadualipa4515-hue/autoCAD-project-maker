#!/usr/bin/env python3
"""
AutoCAD Agent — command-line interface.

Examples
--------
    python main.py plan.jpg
    python main.py plan.jpg --output out/plan.dxf --scale 1:100 --units mm
    python main.py scan.pdf --dwg
    python main.py sketch.png --ref-length 5000 --ref-pixels 250
    python main.py plan.jpg --threshold 12 --min-line-length 60 --snap-tolerance 8
    python main.py plan.jpg --vision-llm          # needs ANTHROPIC_API_KEY
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow both `python main.py` (script) and `python -m autocad_agent.main`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from autocad_agent.config import Config
    from autocad_agent.pipeline import run_pipeline
else:  # pragma: no cover - package import path
    from .config import Config
    from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autocad-agent",
        description="Convert a building-plan image (JPG/PNG/PDF/...) into an "
                    "editable AutoCAD DXF/DWG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("input", help="Input image or PDF file")
    p.add_argument("-o", "--output", default="output/plan.dxf",
                   help="Output DXF path (default: output/plan.dxf)")
    p.add_argument("--scale", default=None,
                   help="Drawing scale, e.g. 1:100 (default: 1:100)")
    p.add_argument("--units", default=None, choices=["mm", "cm", "m", "in", "ft"],
                   help="Drawing units (default: mm)")
    p.add_argument("--dwg", action="store_true",
                   help="Also convert to DWG via ODA File Converter")
    p.add_argument("--ref-length", type=float, default=None,
                   help="Known real length in mm (use with --ref-pixels)")
    p.add_argument("--ref-pixels", type=float, default=None,
                   help="Pixel length of the known reference in the image")
    p.add_argument("--threshold", type=int, default=None,
                   help="Adaptive threshold constant (default 10; higher = less ink)")
    p.add_argument("--min-line-length", type=int, default=None,
                   help="Minimum wall length in pixels (default 40)")
    p.add_argument("--snap-tolerance", type=float, default=None,
                   help="Endpoint snapping tolerance in pixels (default 6)")
    p.add_argument("--no-preview", action="store_true",
                   help="Skip rendering preview.png")
    p.add_argument("--vision-llm", action="store_true",
                   help="Use the Anthropic vision model to label rooms "
                        "(requires ANTHROPIC_API_KEY)")
    p.add_argument("--ocr-engine", default=None,
                   choices=["auto", "easyocr", "tesseract"],
                   help="OCR engine to use (default: auto)")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--version", action="version", version="autocad-agent 1.0.0")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config()
    cfg.apply_cli_overrides(
        scale=args.scale,
        units=args.units,
        dwg=args.dwg,
        threshold=args.threshold,
        min_line_length=args.min_line_length,
        snap_tolerance=args.snap_tolerance,
        use_vision_llm=args.vision_llm,
    )
    if args.ref_length and args.ref_pixels:
        cfg.scale.reference_length_mm = args.ref_length
        cfg.scale.reference_pixels = args.ref_pixels
    if args.ocr_engine:
        cfg.ocr.engine = args.ocr_engine
    cfg.log_level = args.log_level

    inp = Path(args.input)
    if not inp.exists():
        print(f"error: input file not found: {inp}", file=sys.stderr)
        return 2

    print(f"\n  AutoCAD Agent — {inp.name}")
    print(f"  output: {args.output}\n")

    result = run_pipeline(
        inp, args.output, cfg,
        make_preview=not args.no_preview,
    )

    if not result.ok:
        print(f"\n  FAILED: {result.error}\n", file=sys.stderr)
        return 1

    model = result.model
    print("\n  ── Result ─────────────────────────────────────────")
    if model:
        s = model.summary()
        print(f"  walls      : {s['walls']}")
        print(f"  doors      : {s['doors']}")
        print(f"  windows    : {s['windows']}")
        print(f"  rooms      : {s['rooms']}")
        print(f"  texts      : {s['texts']}")
        print(f"  scale      : {s['mm_per_px']:.4f} mm/px  ({s['scale_method']})")
    print(f"  DXF        : {result.dxf_path}")
    if result.dwg_path:
        print(f"  DWG        : {result.dwg_path}")
    if result.preview_path:
        print(f"  preview    : {result.preview_path}")
    print(f"  elapsed    : {result.elapsed_s:.2f}s")

    if result.warnings:
        print("\n  ── Warnings ───────────────────────────────────────")
        for w in result.warnings:
            print(f"  ! {w}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
