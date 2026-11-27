# AutoCAD Agent

Turn a photo, scan, screenshot or hand sketch of a **building plan** into a
clean, **fully editable AutoCAD drawing** — real `LINE`, `LWPOLYLINE`, `ARC`,
`TEXT` and `DIMENSION` entities on proper layers, not a traced bitmap.

```
input.jpg  ──►  preprocess  ──►  detect  ──►  OCR  ──►  scale
                                                          │
                                                          ▼
              plan.dxf  ◄──  cad_writer  ◄──  cleanup  ◄──┘
                  │
                  ├──►  plan.dwg   (optional, via ODA File Converter)
                  └──►  preview.png (original vs. vector, side by side)
```

---

## 1. Architecture

| Stage | Module | What it does |
|---|---|---|
| 1. Input & preprocessing | `modules/preprocess.py` | Loads JPG/PNG/BMP/TIFF/WEBP/PDF, grayscale, downscale, perspective fix, deskew, background flattening, denoise, adaptive threshold, invert-if-dark |
| 2. Structure detection | `modules/detect.py` | Walls (thick-stroke mask → skeleton → Hough/LSD → merge → snap → recentre), doors (thin-stroke arc fitting), windows (parallel thin glazing lines), rooms (closed contours) |
| 3. Text & dimensions | `modules/ocr.py` | Tesseract or EasyOCR, word merging, dimension parsing (`3600`, `3.60 m`, `12'-6"`) |
| 4. Scale calibration | `modules/scale.py` | User reference → dimension text → `--scale` string → A4 fallback; pixel → mm, Y-axis flip |
| 5. Geometry cleanup | `modules/cleanup.py` | Drop noise, dedupe, straighten, close gaps, snap endpoints, join polylines |
| 6. CAD generation | `modules/cad_writer.py` | Layers, blocks, wall slabs, door/window inserts, text, dimensions, `$INSUNITS=4` |
| 6b. DWG (optional) | `modules/dwg.py` | DXF → DWG through ODA File Converter, skipped gracefully when absent |
| 7. Verification | `modules/verify.py` | Renders the DXF back to PNG and builds `preview.png` |

Shared data model: `modules/model.py` (`Segment`, `Arc`, `Door`, `Window`,
`Room`, `TextItem`, `PlanModel`). All tunables: `config.py`.

**Coordinate convention.** Detection works in image pixels (origin top-left,
Y down). `PlanModel.to_cad()` converts to millimetres and flips Y once, so CAD
space has its origin at the bottom-left, as AutoCAD expects.

---

## 2. Installation

### 2.1 Python

Python **3.10+** is required.

```bash
git clone <this-repo> autocad_agent
cd autocad_agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2.2 Tesseract (required for text recognition)

| OS | Command |
|---|---|
| Ubuntu / Debian | `sudo apt-get install tesseract-ocr` |
| Fedora | `sudo dnf install tesseract` |
| macOS | `brew install tesseract` |
| Windows | Install from <https://github.com/UB-Mannheim/tesseract/wiki>, then add its folder to `PATH` |

Verify: `tesseract --version`

If Tesseract is not on `PATH` on Windows, point pytesseract at it:

```python
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

### 2.3 EasyOCR (optional, better accuracy)

```bash
pip install easyocr
```

Then use `--ocr-engine easyocr` (or leave `auto`, which prefers EasyOCR when
importable). EasyOCR downloads model weights on first use (~100 MB).

### 2.4 ODA File Converter (optional, for DWG output)

The ODA File Converter is free but requires a (free) registration.

1. Download from <https://www.opendesign.com/guestfiles/oda_file_converter>
2. Install:
   - **Linux**: `sudo dpkg -i ODAFileConverter_QT6_lnxX64_*.deb`
   - **Windows**: run the installer
   - **macOS**: open the `.dmg`
3. Either make sure the binary is on `PATH`, or set:

```bash
export ODA_CONVERTER=/usr/bin/ODAFileConverter        # Linux/macOS
set ODA_CONVERTER=C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe   # Windows
```

Without it, `--dwg` is skipped with a clear message — the DXF is always written.

### 2.5 Vision LLM (optional)

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-sonnet-4-5     # optional override
```

Then pass `--vision-llm` to have the model label rooms semantically.

---

## 3. Usage

### 3.1 Command line

```bash
# Simplest
python main.py plan.jpg

# Full example from the brief
python main.py input.jpg --output plan.dxf --scale 1:100 --units mm --dwg

# PDF input, DWG output
python main.py scan.pdf --dwg

# Calibrate from a known reference (5000 mm = 250 px in the image)
python main.py sketch.png --ref-length 5000 --ref-pixels 250

# Tune detection for a noisy photo
python main.py photo.jpg --threshold 14 --min-line-length 60 --snap-tolerance 8

# Semantic room labels via the vision model
python main.py plan.jpg --vision-llm
```

| Flag | Meaning |
|---|---|
| `-o, --output` | Output DXF path (default `output/plan.dxf`) |
| `--scale` | Drawing scale, e.g. `1:100` |
| `--units` | `mm` `cm` `m` `in` `ft` |
| `--dwg` | Also convert to DWG |
| `--ref-length` / `--ref-pixels` | Known real length and its pixel length |
| `--threshold` | Adaptive threshold constant (higher = less ink) |
| `--min-line-length` | Minimum wall length in px |
| `--snap-tolerance` | Endpoint snapping tolerance in px |
| `--ocr-engine` | `auto` `tesseract` `easyocr` |
| `--vision-llm` | Use Anthropic vision model for room labels |
| `--no-preview` | Skip `preview.png` |
| `--log-level` | `DEBUG` `INFO` `WARNING` `ERROR` |

### 3.2 GUI

```bash
streamlit run app.py
```

Upload a plan, adjust threshold / min line length / snap tolerance / scale,
convert, compare the original with the vector result, and download DXF or DWG.

### 3.3 As a library

```python
from autocad_agent.config import Config
from autocad_agent.pipeline import run_pipeline

cfg = Config()
cfg.scale.default_scale = "1:50"
cfg.cad.try_dwg = True

result = run_pipeline("plan.jpg", "out/plan.dxf", cfg)
print(result.ok, result.model.summary())
print(result.dxf_path, result.preview_path)
```

### 3.4 Tests

```bash
pytest -q
```

38 tests covering geometry, preprocessing, detection, OCR parsing, scale
calibration, cleanup, DXF structure and the end-to-end pipeline. They use
synthetic plans and need neither Tesseract nor ODA.

Generate the sample plans yourself:

```bash
python -m autocad_agent.tests.synthetic
```

---

## 4. Output

`plan.dxf` (AutoCAD 2010 / R2010, `$INSUNITS = 4` = millimetres) contains:

| Layer | Colour | Lineweight | Contents |
|---|---|---|---|
| `WALLS` | 7 (white/black) | 0.50 mm | Closed `LWPOLYLINE` wall slabs with real thickness |
| `DOORS` | 3 (green) | 0.25 mm | `INSERT` of the `DOOR` block (arc + leaf) |
| `WINDOWS` | 5 (blue) | 0.25 mm | `INSERT` of the `WINDOW` block (3 parallel lines) |
| `DIMENSIONS` | 1 (red) | 0.18 mm | `DIMENSION` entities, dimstyle `PLAN` |
| `TEXT` | 2 (yellow) | 0.18 mm | Room names and labels |
| `FURNITURE` | 8 (grey) | 0.18 mm | Room outline reference geometry |
| `AXES` | 6 (magenta) | 0.13 mm | Wall centre lines (dashed) |

Everything is editable: move a wall, change a layer colour, edit a dimension —
it behaves like a drawing you made by hand.

---

## 5. How to improve accuracy

The classical CV pipeline is deliberately dependency-light and works well on
clean, high-contrast plans. For production-grade accuracy on messy real-world
scans, the highest-leverage improvements are:

1. **Train a segmentation model for walls.** A U-Net / SegFormer trained on
   rasterised floor plans (CubiCasa5K, R2V, FloorPlanCAD) predicts a wall mask
   far more robustly than thresholding. Replace `_thick_stroke_mask` with the
   model's output; the rest of the pipeline (skeleton → Hough → merge) is
   unchanged.
2. **Train an object detector for symbols.** A YOLOv8 model with classes
   `door`, `window`, `stair`, `column`, `fixture` removes the geometric
   heuristics in `detect_doors` / `detect_windows` entirely. ~2–5k labelled
   symbols is enough for a strong baseline.
3. **Vectorise with a learned approach.** Instead of Hough, fit primitives to
   the predicted mask with `cv2.findContours` + `approxPolyDP`, or use a
   polygon-RNN / boundary-refinement model (like those used for building
   footprints) to get clean orthogonal polygons directly.
4. **Use the vision LLM more aggressively.** Beyond room labels, ask it to
   return a JSON list of walls/doors/windows with approximate coordinates, then
   reconcile that with the CV result (agreement = high confidence).
5. **Multi-scale + tiling.** Run detection at 2–3 scales and merge, which
   recovers both long walls and small symbols in large sheets.
6. **Better OCR.** EasyOCR or PaddleOCR with a plan-specific fine-tune, plus
   layout-aware post-processing (a dimension string belongs to the nearest
   parallel wall).
7. **Human-in-the-loop.** A small review UI where the user drags a wall or
   confirms a door is far cheaper than perfecting the model, and it is what
   commercial tools do.

---

## 6. Known limitations (honest list)

- **Not a CAD-grade survey.** Output is a *starting point* to clean up in
  AutoCAD, not a certified drawing. Expect to fix a few walls by hand.
- **Scale is a guess unless you supply it.** Without dimension text or
  `--ref-length`, the drawing is geometrically correct but its absolute size is
  arbitrary (A4 assumption). Always pass `--ref-length`/`--ref-pixels` or rely
  on readable dimension strings.
- **Hand sketches are hard.** Wobbly, non-parallel lines defeat the
  orthogonal snapping; results are approximate.
- **Curved walls** are detected as short straight runs, not arcs.
- **Doors** are found by fitting quarter-circle arcs to thin strokes. Doors
  drawn as a plain gap with no swing arc, sliding doors, and double doors are
  usually missed.
- **Windows** need the standard 2–3 parallel glazing lines. A window drawn as a
  single thin line inside a wall may be missed.
- **Text** depends on Tesseract/EasyOCR quality; small or rotated labels are
  often misread (`BEDROOM` → `BECROOM`). Room names are cosmetic — they do not
  affect geometry.
- **Multiple floors in one image** are processed as a single drawing; there is
  no automatic floor separation. Crop per floor, or split the DXF afterwards.
- **Furniture, stairs, sanitary fixtures, hatching and grid lines** are not
  modelled. Hatching in particular can be mistaken for walls.
- **Very low resolution** (<400 px on the long side) or heavy JPEG artefacts
  degrade every stage; the tool warns but cannot fix it.
- **DWG** requires the ODA File Converter; it is never bundled.
- **Perspective correction** assumes the sheet is the largest quadrilateral in
  the frame. A plan photographed on a cluttered desk may be cropped wrongly.
- **Performance** is single-threaded; a 4000 px sheet takes a few seconds.

---

## 7. Project layout

```
autocad_agent/
├── main.py                 CLI entry point
├── app.py                  Streamlit GUI
├── config.py               All tunable parameters
├── pipeline.py             Orchestrates the seven stages
├── requirements.txt
├── README.md
├── modules/
│   ├── model.py            Shared dataclasses
│   ├── preprocess.py       Stage 1
│   ├── detect.py           Stage 2
│   ├── ocr.py              Stage 3
│   ├── scale.py            Stage 4
│   ├── cleanup.py          Stage 5
│   ├── cad_writer.py       Stage 6
│   ├── dwg.py              Stage 6b (ODA)
│   └── verify.py           Stage 7
├── tests/
│   ├── synthetic.py        Synthetic plan generator
│   └── test_pipeline.py    38 unit + integration tests
└── samples/                Generated sample plans
```

---

## 8. License / attribution

Sample plans are generated procedurally by `tests/synthetic.py` — no
third-party drawing is included. `ezdxf` is MIT-licensed; OpenCV is Apache-2.0;
Tesseract is Apache-2.0; the ODA File Converter is free-to-use under ODA's
terms.
