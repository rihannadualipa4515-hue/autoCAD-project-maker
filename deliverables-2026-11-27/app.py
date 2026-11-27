"""
AutoCAD Agent — Streamlit GUI.

Run with:
    streamlit run app.py

Upload a plan, tune the parameters, convert, preview the result side by side
with the original, and download the DXF (and DWG when ODA is installed).
"""

from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path

import streamlit as st

from autocad_agent.config import Config
from autocad_agent.pipeline import run_pipeline

st.set_page_config(page_title="AutoCAD Agent", page_icon="📐", layout="wide")

# --------------------------------------------------------------------------- #
# Sidebar — parameters
# --------------------------------------------------------------------------- #
st.sidebar.title("📐 AutoCAD Agent")
st.sidebar.caption("Turn a building-plan image into an editable DXF/DWG.")

with st.sidebar.expander("Image preprocessing", expanded=False):
    threshold = st.slider(
        "Threshold constant", 2, 30, 10,
        help="Higher = less ink detected. Raise it for grey/noisy scans.",
    )
    deskew = st.checkbox("Auto-deskew (fix rotation)", value=True)
    perspective = st.checkbox("Fix perspective", value=True)
    remove_bg = st.checkbox("Remove paper texture / shadows", value=True)

with st.sidebar.expander("Detection", expanded=True):
    min_line = st.slider(
        "Minimum wall length (px)", 10, 200, 40,
        help="Shorter segments are treated as noise.",
    )
    snap_tol = st.slider(
        "Endpoint snap tolerance (px)", 1, 20, 6,
        help="Corners closer than this are joined exactly.",
    )
    detect_doors = st.checkbox("Detect doors", value=True)
    detect_windows = st.checkbox("Detect windows", value=True)
    detect_rooms = st.checkbox("Detect rooms", value=True)

with st.sidebar.expander("Scale & units", expanded=True):
    scale_str = st.text_input("Drawing scale", value="1:100",
                              help="Used when no dimension text is found.")
    units = st.selectbox("Units", ["mm", "cm", "m", "in", "ft"], index=0)
    use_ref = st.checkbox("Use a known reference length", value=False)
    ref_len = ref_px = None
    if use_ref:
        ref_len = st.number_input("Real length (mm)", min_value=1.0, value=5000.0)
        ref_px = st.number_input("Its length in the image (px)", min_value=1.0, value=250.0)

with st.sidebar.expander("Output", expanded=False):
    want_dwg = st.checkbox("Also produce DWG (needs ODA)", value=False)
    ocr_engine = st.selectbox("OCR engine", ["auto", "tesseract", "easyocr"], index=0)
    use_llm = st.checkbox("Use vision LLM for room labels", value=False,
                          help="Requires ANTHROPIC_API_KEY.")

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.title("AutoCAD Agent")
st.write(
    "Upload a floor plan (JPG, PNG, BMP, TIFF, WEBP or PDF). The app detects "
    "walls, doors, windows and rooms, reads the text, and writes a real, "
    "editable DXF with proper layers."
)

uploaded = st.file_uploader(
    "Choose a plan image or PDF",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "pdf"],
)

if uploaded is None:
    st.info("Upload a file to begin. Try one of the sample plans in `samples/`.")
    st.stop()

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Original")
    if uploaded.type == "application/pdf":
        st.info("PDF uploaded — the first page will be used.")
    else:
        st.image(uploaded, use_container_width=True)

if st.button("Convert to DXF", type="primary", use_container_width=True):
    cfg = Config()
    cfg.preprocess.adaptive_c = threshold
    cfg.preprocess.deskew = deskew
    cfg.preprocess.perspective_fix = perspective
    cfg.preprocess.remove_background = remove_bg
    cfg.detect.wall_min_length_px = min_line
    cfg.detect.hough_min_line_len = min_line
    cfg.detect.detect_doors = detect_doors
    cfg.detect.detect_windows = detect_windows
    cfg.detect.detect_rooms = detect_rooms
    cfg.cleanup.endpoint_snap_px = float(snap_tol)
    cfg.scale.default_scale = scale_str
    cfg.scale.units = units
    cfg.cad.try_dwg = want_dwg
    cfg.ocr.engine = ocr_engine
    cfg.detect.use_vision_llm = use_llm
    if use_ref and ref_len and ref_px:
        cfg.scale.reference_length_mm = float(ref_len)
        cfg.scale.reference_pixels = float(ref_px)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        suffix = Path(uploaded.name).suffix or ".png"
        in_path = tmp_path / f"input{suffix}"
        in_path.write_bytes(uploaded.getbuffer())

        out_path = tmp_path / "plan.dxf"

        progress = st.progress(0.0, text="Starting…")

        def _cb(stage: str, frac: float) -> None:
            progress.progress(min(1.0, frac), text=stage)

        with st.spinner("Running the pipeline…"):
            result = run_pipeline(in_path, out_path, cfg, make_preview=True,
                                  progress_cb=_cb)

        progress.progress(1.0, text="Done")

        if not result.ok:
            st.error(f"Conversion failed: {result.error}")
            st.stop()

        # ── Results ──────────────────────────────────────────────────────── #
        st.success(f"Converted in {result.elapsed_s:.1f}s")

        m = result.model
        if m:
            s = m.summary()
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Walls", s["walls"])
            c2.metric("Doors", s["doors"])
            c3.metric("Windows", s["windows"])
            c4.metric("Rooms", s["rooms"])
            c5.metric("Texts", s["texts"])
            st.caption(
                f"Scale: {s['mm_per_px']:.4f} mm/px "
                f"({s['scale_method']}, confidence {s['scale_confidence']:.0%})"
            )

        if result.preview_path and result.preview_path.exists():
            st.subheader("Original vs. vector result")
            st.image(str(result.preview_path), use_container_width=True)

        if result.warnings:
            with st.expander("Warnings", expanded=True):
                for w in result.warnings:
                    st.warning(w)

        # ── Downloads ────────────────────────────────────────────────────── #
        st.subheader("Download")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇ Download DXF",
                data=Path(result.dxf_path).read_bytes(),
                file_name="plan.dxf",
                mime="application/dxf",
                use_container_width=True,
            )
        with d2:
            if result.dwg_path and Path(result.dwg_path).exists():
                st.download_button(
                    "⬇ Download DWG",
                    data=Path(result.dwg_path).read_bytes(),
                    file_name="plan.dwg",
                    mime="application/acad",
                    use_container_width=True,
                )
            else:
                st.button("DWG unavailable (install ODA)", disabled=True,
                          use_container_width=True)

        with st.expander("Entity census"):
            st.json(result.report.get("entities", {}))
