"""
Pipeline orchestrator.

`run_pipeline()` wires the seven stages together and returns a result object
with every artefact path. Both the CLI (`main.py`) and the GUI (`app.py`) call
this single function, so behaviour is identical in both front-ends.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .modules import cad_writer, cleanup, detect, dwg, ocr, preprocess, scale, verify
from .modules.model import PlanModel

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Everything one run produced."""

    dxf_path: Optional[Path] = None
    dwg_path: Optional[Path] = None
    preview_path: Optional[Path] = None
    vector_preview_path: Optional[Path] = None
    model: Optional[PlanModel] = None
    report: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    ok: bool = False
    error: Optional[str] = None


def run_pipeline(input_path: str | Path,
                 output_path: str | Path = "output/plan.dxf",
                 cfg: Optional[Config] = None,
                 make_preview: bool = True,
                 progress_cb=None) -> PipelineResult:
    """
    Run the full image -> DXF pipeline.

    Parameters
    ----------
    input_path   : image or PDF to convert
    output_path  : where to write the DXF
    cfg          : Config instance (defaults are used when omitted)
    make_preview : render preview.png side-by-side comparison
    progress_cb  : optional callable(stage_name: str, fraction: float)
    """
    cfg = cfg or Config()
    t0 = time.time()
    result = PipelineResult()

    def step(name: str, frac: float) -> None:
        log.info("── %s", name)
        if progress_cb:
            try:
                progress_cb(name, frac)
            except Exception:  # noqa: BLE001 - a UI callback must never break the run
                pass

    try:
        # 1 ── preprocess ---------------------------------------------------- #
        step("Preprocessing image", 0.05)
        pre = preprocess.preprocess(input_path, cfg.preprocess)
        result.warnings.extend(pre.warnings)

        # 2 ── OCR (before detection, so text can be masked out) ------------ #
        step("Recognising text and dimensions", 0.20)
        texts = ocr.recognize_text(pre.binary, cfg.ocr)

        # 3 ── detect -------------------------------------------------------- #
        step("Detecting walls, doors, windows, rooms", 0.35)
        model = detect.detect(pre.binary, pre.gray, cfg.detect, texts=texts)
        model.texts = texts

        # 4 ── scale --------------------------------------------------------- #
        step("Calibrating scale", 0.55)
        model = scale.calibrate(model, cfg.scale)

        # 5 ── cleanup ------------------------------------------------------- #
        step("Cleaning up geometry", 0.65)
        model = cleanup.cleanup(model, cfg.cleanup)

        # 6 ── CAD ----------------------------------------------------------- #
        step("Writing DXF", 0.78)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        dxf_path = cad_writer.write_dxf(model, out, cfg.cad)
        result.dxf_path = dxf_path
        result.model = model

        # 6b ── optional DWG ------------------------------------------------- #
        if cfg.cad.try_dwg:
            step("Converting DXF to DWG", 0.86)
            dwg_path = dwg.convert_dxf_to_dwg(
                dxf_path, dxf_path.with_suffix(".dwg"),
                converter=cfg.cad.oda_converter_path,
            )
            if dwg_path:
                result.dwg_path = dwg_path
            else:
                result.warnings.append(
                    "DWG conversion skipped — ODA File Converter not found. "
                    "See README for installation."
                )

        # 7 ── verify -------------------------------------------------------- #
        if make_preview:
            step("Rendering verification preview", 0.92)
            rep = verify.verify(dxf_path, input_path, out.parent)
            result.report = rep
            if rep.get("comparison"):
                result.preview_path = Path(rep["comparison"])
            if rep.get("rendered"):
                result.vector_preview_path = Path(rep["rendered"])

        result.ok = True
        step("Done", 1.0)

    except Exception as exc:  # noqa: BLE001 - report, don't crash the caller
        log.exception("Pipeline failed")
        result.ok = False
        result.error = f"{type(exc).__name__}: {exc}"

    result.elapsed_s = time.time() - t0
    log.info("Pipeline finished in %.2fs (ok=%s)", result.elapsed_s, result.ok)
    return result
