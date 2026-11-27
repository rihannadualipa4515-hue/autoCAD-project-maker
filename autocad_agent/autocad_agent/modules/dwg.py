"""
Optional DXF -> DWG conversion through the ODA File Converter.

The ODA File Converter is a free (registration required) command-line tool from
the Open Design Alliance. It is *not* bundled here; if it is missing we skip the
conversion gracefully and tell the user how to install it.

Installation
------------
Linux   : download the .deb / .rpm from https://www.opendesign.com/guestfiles/oda_file_converter
          sudo dpkg -i ODAFileConverter_QT6_lnxX64_8.3dll_25.4.deb
          (binary usually lands at /usr/bin/ODAFileConverter)
Windows : run the installer, then either add its folder to PATH or set
          ODA_CONVERTER=C:\\Program Files\\ODA\\ODAFileConverter\\ODAFileConverter.exe
macOS   : install the .dmg, binary at
          /Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter

Usage
-----
    ODAFileConverter <in_dir> <out_dir> <out_ver> <out_file_type> <recurse> <audit> [filter]
e.g.
    ODAFileConverter in/ out/ ACAD2018 DWG 0 1
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

CANDIDATE_NAMES = [
    "ODAFileConverter",
    "ODAFileConverter.exe",
    "TeighaFileConverter",
]

CANDIDATE_PATHS = [
    "/usr/bin/ODAFileConverter",
    "/usr/local/bin/ODAFileConverter",
    "/opt/ODA/ODAFileConverter",
    "/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
    r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe",
    r"C:\Program Files (x86)\ODA\ODAFileConverter\ODAFileConverter.exe",
]

INSTALL_HINT = (
    "DWG output needs the free ODA File Converter.\n"
    "  Linux  : download the .deb from https://www.opendesign.com/guestfiles/oda_file_converter\n"
    "           then: sudo dpkg -i ODAFileConverter_*.deb\n"
    "  Windows: run the installer and add its folder to PATH, or set\n"
    "           ODA_CONVERTER=C:\\Program Files\\ODA\\ODAFileConverter\\ODAFileConverter.exe\n"
    "  macOS  : install the .dmg (binary inside ODAFileConverter.app)\n"
    "Alternatively set the ODA_CONVERTER environment variable to the binary path."
)


def find_oda_converter(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate the ODA File Converter binary, or return None."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        log.warning("ODA_CONVERTER points to a missing file: %s", explicit_path)

    env = os.environ.get("ODA_CONVERTER")
    if env and Path(env).is_file():
        return env

    for name in CANDIDATE_NAMES:
        found = shutil.which(name)
        if found:
            return found

    for path in CANDIDATE_PATHS:
        if Path(path).is_file():
            return path

    return None


def convert_dxf_to_dwg(dxf_path: str | Path, dwg_path: Optional[str | Path] = None,
                       converter: Optional[str] = None,
                       out_version: str = "ACAD2018",
                       timeout: int = 120) -> Optional[Path]:
    """
    Convert a DXF to DWG. Returns the DWG path, or None if unavailable/failed.

    Never raises: a missing converter is a normal, expected condition.
    """
    dxf_path = Path(dxf_path)
    if not dxf_path.is_file():
        log.error("DXF not found for DWG conversion: %s", dxf_path)
        return None

    binary = find_oda_converter(converter)
    if not binary:
        log.warning("ODA File Converter not found — skipping DWG output.\n%s", INSTALL_HINT)
        return None

    dwg_path = Path(dwg_path) if dwg_path else dxf_path.with_suffix(".dwg")
    dwg_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="oda_") as tmp:
        in_dir = Path(tmp) / "in"
        out_dir = Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        shutil.copy2(dxf_path, in_dir / dxf_path.name)

        cmd = [binary, str(in_dir), str(out_dir), out_version, "DWG", "0", "1"]
        log.info("Running ODA File Converter: %s", " ".join(cmd))
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            log.error("ODA File Converter timed out after %ds", timeout)
            return None
        except OSError as exc:
            log.error("Could not execute ODA File Converter: %s", exc)
            return None

        produced = list(out_dir.glob("*.dwg"))
        if not produced:
            log.error("ODA produced no DWG (exit %s). stderr: %s",
                      proc.returncode, (proc.stderr or "").strip()[:500])
            return None

        shutil.move(str(produced[0]), str(dwg_path))

    log.info("DWG written: %s (%.1f KB)", dwg_path, dwg_path.stat().st_size / 1024.0)
    return dwg_path
