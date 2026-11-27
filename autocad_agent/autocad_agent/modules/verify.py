"""
Step 7 — Verification.

Renders the generated DXF back to a raster image with the ezdxf drawing add-on
and matplotlib, then builds a side-by-side comparison against the original
input so the user can judge quality at a glance.

Outputs:
    preview.png          side-by-side (original | vector result)
    preview_vector.png   the DXF render on its own
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import ezdxf
import matplotlib
matplotlib.use("Agg")           # headless: no display needed
import matplotlib.pyplot as plt
import numpy as np

log = logging.getLogger(__name__)


def render_dxf(dxf_path: str | Path, png_path: str | Path,
               size_px: int = 1400, dpi: int = 150) -> Optional[Path]:
    """Render a DXF to a PNG. Returns the path, or None on failure."""
    dxf_path = Path(dxf_path)
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from ezdxf.addons.drawing import RenderContext, Frontend
        from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
        from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy
    except ImportError as exc:
        log.error("ezdxf drawing add-on unavailable: %s", exc)
        return None

    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception as exc:  # noqa: BLE001
        log.error("Could not read DXF for rendering: %s", exc)
        return None

    msp = doc.modelspace()
    if len(msp) == 0:
        log.warning("DXF has no entities — nothing to render")

    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    try:
        ctx = RenderContext(doc)
        backend = MatplotlibBackend(ax)
        config = Configuration(background_policy=BackgroundPolicy.WHITE)
        Frontend(ctx, backend, config=config).draw_layout(msp, finalize=True)
        fig.savefig(str(png_path), dpi=dpi, facecolor="white")
    except Exception as exc:  # noqa: BLE001
        log.error("Rendering failed: %s", exc)
        plt.close(fig)
        return None
    finally:
        plt.close(fig)

    log.info("Rendered DXF preview: %s", png_path)
    return png_path


def _load_image(path: str | Path) -> Optional[np.ndarray]:
    """Load an image as RGB numpy array (works for PNG/JPG/PDF-rendered PNG)."""
    try:
        from PIL import Image
        with Image.open(str(path)) as im:
            return np.array(im.convert("RGB"))
    except Exception as exc:  # noqa: BLE001
        log.error("Could not load image %s: %s", path, exc)
        return None


def make_comparison(original_path: str | Path, dxf_path: str | Path,
                    out_path: str | Path = "preview.png",
                    title: str = "AutoCAD Agent — original vs. vector result"
                    ) -> Optional[Path]:
    """Build the side-by-side comparison image."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vector_png = out_path.with_name(out_path.stem + "_vector.png")
    rendered = render_dxf(dxf_path, vector_png)
    if rendered is None:
        log.error("Could not render the DXF — comparison skipped")
        return None

    original = _load_image(original_path)
    vector = _load_image(rendered)
    if original is None or vector is None:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=110)
    axes[0].imshow(original)
    axes[0].set_title("Original input", fontsize=13)
    axes[0].axis("off")

    axes[1].imshow(vector)
    axes[1].set_title("Generated DXF (vector)", fontsize=13)
    axes[1].axis("off")

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    log.info("Comparison saved: %s", out_path)
    return out_path


def verify(dxf_path: str | Path, original_path: Optional[str | Path] = None,
           out_dir: str | Path = "output") -> dict:
    """
    Run verification and return a small report dict.

    Always renders the DXF; builds the comparison only when an original is given.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"dxf": str(dxf_path), "rendered": None, "comparison": None}

    vector_png = out_dir / "preview_vector.png"
    if render_dxf(dxf_path, vector_png):
        report["rendered"] = str(vector_png)

    if original_path:
        comp = make_comparison(original_path, dxf_path, out_dir / "preview.png")
        if comp:
            report["comparison"] = str(comp)

    # Entity census — a quick sanity check that the DXF is not empty.
    try:
        doc = ezdxf.readfile(str(dxf_path))
        counts: dict = {}
        for e in doc.modelspace():
            counts[e.dxftype()] = counts.get(e.dxftype(), 0) + 1
        report["entities"] = counts
        report["layers"] = [l.dxf.name for l in doc.layers]
        log.info("DXF entity census: %s", counts)
    except Exception as exc:  # noqa: BLE001
        log.error("Could not audit the DXF: %s", exc)
        report["entities"] = {}

    return report
