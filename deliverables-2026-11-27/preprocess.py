"""
Step 1 — Input & preprocessing.

Turns *any* supported input (JPG/PNG/BMP/TIFF/WEBP/PDF) into a clean, deskewed,
binarised image that the detector can work with:

    load -> grayscale -> downscale -> perspective fix -> deskew
         -> background flatten -> denoise -> adaptive threshold -> invert

The result keeps both the cleaned binary image (for detection) and the original
colour image (for the side-by-side preview).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..config import PreprocessConfig

log = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_PDF_EXT = {".pdf"}


@dataclass
class PreprocessResult:
    """Output of the preprocessing stage."""

    binary: np.ndarray                       # uint8, 0/255, ink = 255
    gray: np.ndarray                         # cleaned grayscale
    original: np.ndarray                     # original colour (BGR) for preview
    deskew_angle: float = 0.0
    perspective_applied: bool = False
    scale_factor: float = 1.0                # applied downscale factor
    pages: int = 1
    warnings: List[str] = field(default_factory=list)

    @property
    def size(self) -> Tuple[int, int]:
        h, w = self.binary.shape[:2]
        return (w, h)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_pdf(path: Path, dpi: int) -> List[np.ndarray]:
    """Rasterise every page of a PDF to a BGR image using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Reading PDF input requires PyMuPDF. Install it with: pip install PyMuPDF"
        ) from exc

    pages: List[np.ndarray] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(str(path)) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8)
            arr = arr.reshape(pix.height, pix.width, pix.n)
            if pix.n == 3:
                img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif pix.n == 4:
                img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            else:
                img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            pages.append(img)
    return pages


def load_image(path: str | Path, cfg: PreprocessConfig) -> Tuple[np.ndarray, int]:
    """Load an image or the first page of a PDF. Returns (BGR image, page_count)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = path.suffix.lower()
    if ext in SUPPORTED_PDF_EXT:
        pages = _load_pdf(path, cfg.target_dpi)
        if not pages:
            raise ValueError(f"PDF has no pages: {path}")
        log.info("Loaded PDF %s (%d page(s), first page used)", path.name, len(pages))
        return pages[0], len(pages)

    if ext not in SUPPORTED_IMAGE_EXT:
        raise ValueError(
            f"Unsupported input format '{ext}'. Supported: "
            f"{sorted(SUPPORTED_IMAGE_EXT | SUPPORTED_PDF_EXT)}"
        )

    # cv2.imread does not handle non-ASCII paths on Windows; use imdecode.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {path}")
    log.info("Loaded image %s (%dx%d)", path.name, img.shape[1], img.shape[0])
    return img, 1


# --------------------------------------------------------------------------- #
# Geometry corrections
# --------------------------------------------------------------------------- #
def _downscale(img: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img, 1.0
    factor = max_dim / float(longest)
    resized = cv2.resize(img, (int(w * factor), int(h * factor)),
                         interpolation=cv2.INTER_AREA)
    log.info("Downscaled %dx%d -> %dx%d (factor %.3f)", w, h,
             resized.shape[1], resized.shape[0], factor)
    return resized, factor


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]      # top-left  (smallest x+y)
    ordered[2] = pts[np.argmax(s)]      # bottom-right (largest x+y)
    ordered[1] = pts[np.argmin(d)]      # top-right (smallest y-x)
    ordered[3] = pts[np.argmax(d)]      # bottom-left
    return ordered


def fix_perspective(img: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Detect the largest page-like quadrilateral and warp it to a rectangle."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, False

    img_area = img.shape[0] * img.shape[1]
    best = None
    best_area = 0.0
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4:
            continue
        area = cv2.contourArea(approx)
        if area > best_area and area > 0.35 * img_area:
            best_area = area
            best = approx

    if best is None:
        return img, False

    quad = _order_quad(best)
    tl, tr, br, bl = quad

    # Only warp when the quad is genuinely skewed. A near-axis-aligned
    # rectangle that already fills the frame needs no correction — warping it
    # would just crop the outer walls away.
    def _ang(a, b):
        return abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))

    top_ang = _ang(tl, tr)
    left_ang = _ang(tl, bl)
    near_rect = (min(abs(top_ang), abs(abs(top_ang) - 180)) < 1.5 and
                 abs(abs(left_ang) - 90) < 1.5)
    covers_frame = best_area > 0.90 * img_area
    if near_rect:
        # Already axis-aligned: warping would only crop the outer walls away.
        log.debug("Page quad already rectangular — skipping perspective warp")
        return img, False

    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 50 or height < 50:
        return img, False

    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                    [0, height - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(img, m, (width, height),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    log.info("Perspective corrected: %dx%d page", width, height)
    return warped, True


def _iter_hough_lines(lines: np.ndarray):
    """
    Yield (x1, y1, x2, y2) from a HoughLinesP result.

    OpenCV 4 returns shape (N, 1, 4); OpenCV 5 returns (N, 4). Handle both.
    """
    arr = np.asarray(lines)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    for row in arr.reshape(-1, 4):
        yield float(row[0]), float(row[1]), float(row[2]), float(row[3])


def estimate_skew(gray: np.ndarray, max_deg: float) -> float:
    """Estimate document rotation using the dominant near-horizontal line angle."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=max(40, gray.shape[1] // 8),
                            maxLineGap=10)
    if lines is None:
        return 0.0

    angles: List[float] = []
    for x1, y1, x2, y2 in _iter_hough_lines(lines):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Fold into [-45, 45] so vertical lines don't dominate.
        if ang > 45:
            ang -= 90
        elif ang < -45:
            ang += 90
        if abs(ang) <= max_deg:
            angles.append(ang)

    if not angles:
        return 0.0
    angle = float(np.median(angles))
    if abs(angle) < 0.15:
        return 0.0
    return angle


def deskew(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the image by -angle around its centre, expanding the canvas."""
    h, w = img.shape[:2]
    centre = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(centre, angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    m[0, 2] += new_w / 2.0 - centre[0]
    m[1, 2] += new_h / 2.0 - centre[1]
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (new_w, new_h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Remove uneven lighting / paper texture via morphological background division."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 15)
    # Divide (not subtract) to normalise illumination.
    norm = cv2.divide(gray, background, scale=255)
    return norm


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def preprocess(path: str | Path, cfg: Optional[PreprocessConfig] = None) -> PreprocessResult:
    """Run the full preprocessing pipeline on one file."""
    cfg = cfg or PreprocessConfig()
    warnings: List[str] = []

    img, pages = load_image(path, cfg)
    original = img.copy()

    img, factor = _downscale(img, cfg.max_dimension)

    if cfg.perspective_fix:
        img, warped = fix_perspective(img)
        if warped:
            original = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    # Handle white-on-black (inverted) drawings before anything else.
    if cfg.invert_if_dark and float(np.mean(gray)) < 110:
        gray = cv2.bitwise_not(gray)
        log.info("Detected dark background — inverted image")

    angle = 0.0
    if cfg.deskew:
        angle = estimate_skew(gray, cfg.max_deskew_deg)
        if angle != 0.0:
            gray = deskew(gray, angle)
            img = deskew(img, angle)
            log.info("Deskewed by %.2f degrees", angle)

    if cfg.remove_background:
        gray = flatten_background(gray)

    k = cfg.blur_kernel if cfg.blur_kernel % 2 == 1 else cfg.blur_kernel + 1
    gray = cv2.GaussianBlur(gray, (k, k), 0)

    if cfg.denoise_strength > 0:
        gray = cv2.fastNlMeansDenoising(gray, None, cfg.denoise_strength, 7, 21)

    block = cfg.adaptive_block if cfg.adaptive_block % 2 == 1 else cfg.adaptive_block + 1
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, cfg.adaptive_c,
    )

    # Light morphological cleanup: drop salt noise, keep strokes.
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                              np.ones((2, 2), np.uint8), iterations=1)

    ink_ratio = float(np.count_nonzero(binary)) / binary.size
    if ink_ratio < 0.002:
        warnings.append("Very little ink detected — the image may be blank or too faint.")
    elif ink_ratio > 0.5:
        warnings.append("Very high ink ratio — threshold may be too aggressive.")

    h, w = binary.shape[:2]
    if max(h, w) < 400:
        warnings.append("Low resolution input (<400px) — detection accuracy will suffer.")

    log.info("Preprocessing done: %dx%d, ink=%.2f%%, deskew=%.2f°",
             w, h, ink_ratio * 100, angle)

    return PreprocessResult(
        binary=binary,
        gray=gray,
        original=original,
        deskew_angle=angle,
        perspective_applied=cfg.perspective_fix,
        scale_factor=factor,
        pages=pages,
        warnings=warnings,
    )
