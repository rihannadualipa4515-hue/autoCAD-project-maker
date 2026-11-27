"""
Central configuration for the AutoCAD Agent.

Every tunable parameter lives here so that no module hard-codes magic numbers
and the GUI can expose the same knobs the CLI uses. Values can be overridden
per-run by passing a dict to `Config.from_dict()` or by editing this file.

Environment variables (all optional):
    ANTHROPIC_API_KEY   enables the optional vision-LLM semantic labelling step
    ANTHROPIC_MODEL     model id for that step (default: claude-sonnet-4-5)
    ODA_CONVERTER       full path to ODAFileConverter if it is not on PATH
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class PreprocessConfig:
    """Image loading / cleaning parameters."""

    target_dpi: int = 200              # PDF rasterisation DPI
    max_dimension: int = 4000          # downscale huge photos to this max side
    blur_kernel: int = 5               # Gaussian blur kernel (odd)
    denoise_strength: int = 7          # fastNlMeansDenoising h parameter
    adaptive_block: int = 31           # adaptive threshold block size (odd)
    adaptive_c: int = 10               # adaptive threshold constant
    deskew: bool = True                # estimate & correct rotation
    max_deskew_deg: float = 15.0       # ignore larger "rotations" (likely noise)
    perspective_fix: bool = True       # detect page quad and warp it flat
    remove_background: bool = True     # flatten paper texture / shadows
    invert_if_dark: bool = True        # handle white-on-black drawings


@dataclass
class DetectConfig:
    """Structure detection parameters."""

    # -- walls ------------------------------------------------------------- #
    wall_min_length_px: int = 40       # ignore shorter wall candidates
    wall_max_gap_px: int = 12          # merge collinear segments closer than this
    wall_thickness_min: int = 6        # px; strokes thinner than this are symbols
    wall_thickness_max: int = 40       # px
    hough_threshold: int = 60
    hough_min_line_len: int = 40
    hough_max_line_gap: int = 8
    use_lsd: bool = True               # also run the LSD line detector
    orthogonal_snap_deg: float = 3.0   # snap to 0/90 within this tolerance
    merge_angle_deg: float = 2.5       # collinear merge angle tolerance

    # -- doors / windows --------------------------------------------------- #
    detect_doors: bool = True
    detect_windows: bool = True
    door_arc_min_radius: int = 12
    door_arc_max_radius: int = 120
    window_min_length_px: int = 25

    # -- rooms ------------------------------------------------------------- #
    detect_rooms: bool = True
    room_min_area_px: int = 4000
    room_close_kernel: int = 5

    # -- optional vision LLM ----------------------------------------------- #
    use_vision_llm: bool = False
    vision_llm_model: str = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    )


@dataclass
class OCRConfig:
    """Text recognition parameters."""

    engine: str = "auto"               # auto | easyocr | tesseract
    languages: str = "eng"             # tesseract lang string / easyocr codes
    min_confidence: float = 0.35
    min_text_height_px: int = 6
    upscale_for_ocr: float = 2.0       # OCR works better on larger text
    detect_dimensions: bool = True     # parse "3600", "3.60 m", "12'-6\"" etc.


@dataclass
class ScaleConfig:
    """Scale calibration parameters."""

    default_scale: str = "1:100"       # used when nothing else is available
    units: str = "mm"                  # mm | cm | m | in | ft
    reference_length_mm: Optional[float] = None   # user-supplied known length
    reference_pixels: Optional[float] = None      # its length in the image
    assume_a4: bool = False            # fall back to A4 page assumption


@dataclass
class CleanupConfig:
    """Geometry cleanup parameters."""

    min_segment_length_px: float = 8.0
    endpoint_snap_px: float = 6.0
    gap_close_px: float = 10.0
    duplicate_tolerance_px: float = 2.0
    straighten_tolerance_deg: float = 1.5
    join_into_polylines: bool = True
    polyline_angle_tolerance_deg: float = 8.0


@dataclass
class CADConfig:
    """DXF output parameters."""

    dxf_version: str = "R2010"
    insunits: int = 4                  # 4 = millimetres
    wall_thickness_mm: float = 200.0   # default wall thickness if not measured
    text_height_mm: float = 250.0
    dimension_text_height_mm: float = 180.0
    door_block_name: str = "DOOR"
    window_block_name: str = "WINDOW"
    add_dimensions: bool = True
    add_axes: bool = True
    try_dwg: bool = False
    oda_converter_path: Optional[str] = field(
        default_factory=lambda: os.environ.get("ODA_CONVERTER")
    )


@dataclass
class Config:
    """Top-level configuration aggregating every stage."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    cleanup: CleanupConfig = field(default_factory=CleanupConfig)
    cad: CADConfig = field(default_factory=CADConfig)

    log_level: str = "INFO"
    output_dir: str = "output"

    # -- helpers ------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Config":
        """Build a Config from a (possibly partial) nested dict."""
        cfg = cls()
        for section_name, section_val in (data or {}).items():
            if not hasattr(cfg, section_name):
                continue
            current = getattr(cfg, section_name)
            if isinstance(section_val, dict) and hasattr(current, "__dataclass_fields__"):
                for k, v in section_val.items():
                    if hasattr(current, k):
                        setattr(current, k, v)
            else:
                setattr(cfg, section_name, section_val)
        return cfg

    def apply_cli_overrides(self, **kwargs: Any) -> "Config":
        """Apply flat CLI overrides such as scale='1:50', units='m'."""
        for key, value in kwargs.items():
            if value is None:
                continue
            if key == "scale":
                self.scale.default_scale = value
            elif key == "units":
                self.scale.units = value
            elif key == "dwg":
                self.cad.try_dwg = bool(value)
            elif key == "threshold":
                self.preprocess.adaptive_c = int(value)
            elif key == "min_line_length":
                self.detect.hough_min_line_len = int(value)
                self.detect.wall_min_length_px = int(value)
            elif key == "snap_tolerance":
                self.cleanup.endpoint_snap_px = float(value)
            elif key == "use_vision_llm":
                self.detect.use_vision_llm = bool(value)
            elif key == "output_dir":
                self.output_dir = value
        return self


# A module-level default instance for convenience imports.
DEFAULT_CONFIG = Config()
