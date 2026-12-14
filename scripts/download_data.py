#!/usr/bin/env python3
"""Generate offline USGS reference JSON and print download instructions for AVIRIS / EnMAP / USGS SPLIB07."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hsi_detection.io import aviris_cuprite_188_wavelengths, build_cuprite_reference_library


def main() -> None:
    lib_path = REPO_ROOT / "data" / "usgs_library" / "cuprite_reference_spectra.json"
    lib_path.parent.mkdir(parents=True, exist_ok=True)
    lib = build_cuprite_reference_library(aviris_cuprite_188_wavelengths())
    lib.save_json(lib_path)
    print(f"[OK] Saved reference library ({len(lib.names())} minerals) to {lib_path}")
    print(
        """
REAL DATASET ACQUISITION GUIDE:
1. AVIRIS Cuprite: https://aviris.jpl.nasa.gov/dataportal/ (f970619t01p02_r02_sc03 or CupriteS1_R188.mat)
   -> python scripts/run_pipeline.py --mode aviris --input data/raw/cuprite/CupriteS1_R188.mat
2. EnMAP L2A: https://eoweb.dlr.de/ (SPECTRAL_IMAGE.TIF + METADATA.XML)
   -> python scripts/run_pipeline.py --mode enmap --input data/raw/enmap/<FILE>-SPECTRAL_IMAGE.TIF --skip-local-rx
3. USGS SPLIB07: https://www.usgs.gov/labs/spectroscopy-lab/science/spectral-library
   -> load via hsi_detection.io.load_usgs_splib07_ascii()
"""
    )


if __name__ == "__main__":
    main()
