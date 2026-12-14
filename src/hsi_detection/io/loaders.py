"""Hyperspectral data loaders for AVIRIS (ENVI / .mat) and EnMAP (GeoTIFF + XML)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat


# Standard AVIRIS water-vapor and noisy edge bands (in nanometers)
DEFAULT_BAD_BAND_WINDOWS_NM: List[Tuple[float, float]] = [
    (0.0, 395.0),       # UV/Blue low-SNR edge
    (1345.0, 1430.0),   # Atmospheric H2O absorption band
    (1795.0, 1970.0),   # Atmospheric H2O absorption band
    (2465.0, 3000.0),   # SWIR thermal/low-SNR edge
]


@dataclass
class HyperspectralCube:
    """Container for a calibrated hyperspectral reflectance cube."""

    data: np.ndarray  # Shape: (H, W, B), float64 reflectance in [0, 1]
    wavelengths_nm: np.ndarray  # Shape: (B,), float64 in nanometers
    sensor: str = "Unknown"
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.data.shape

    @property
    def height(self) -> int:
        return self.data.shape[0]

    @property
    def width(self) -> int:
        return self.data.shape[1]

    @property
    def num_bands(self) -> int:
        return self.data.shape[2]

    def to_matrix(self) -> np.ndarray:
        """Flatten spatial dimensions to shape (N_pixels, B)."""
        return self.data.reshape(-1, self.num_bands)

    def get_band_index(self, target_nm: float) -> int:
        """Return index of band closest to target wavelength in nm."""
        return int(np.argmin(np.abs(self.wavelengths_nm - target_nm)))


def aviris_cuprite_188_wavelengths() -> np.ndarray:
    """
    Return the standard 188-band AVIRIS Cuprite wavelength grid (in nm).

    Standard AVIRIS has 224 channels spanning ~370-2508 nm. After removing the
    36 low-SNR and water-vapor absorption channels (1-2, 104-113, 148-167, 221-224
    in 1-based indexing), 188 channels remain.
    """
    full_224 = np.linspace(370.0, 2508.0, 224)
    # 0-based indices of standard removed channels in CupriteS1_R188
    bad_idx = (
        list(range(0, 2))
        + list(range(103, 113))
        + list(range(147, 167))
        + list(range(220, 224))
    )
    good_mask = np.ones(224, dtype=bool)
    good_mask[bad_idx] = False
    return full_224[good_mask]


def remove_bad_bands(
    cube: HyperspectralCube,
    bad_windows_nm: Optional[List[Tuple[float, float]]] = None,
) -> HyperspectralCube:
    """Remove atmospheric water-vapor absorption bands and sensor edge channels."""
    windows = bad_windows_nm if bad_windows_nm is not None else DEFAULT_BAD_BAND_WINDOWS_NM
    wl = cube.wavelengths_nm
    keep = np.ones_like(wl, dtype=bool)
    for lo, hi in windows:
        keep &= ~((wl >= lo) & (wl <= hi))

    return HyperspectralCube(
        data=cube.data[:, :, keep].copy(),
        wavelengths_nm=wl[keep].copy(),
        sensor=cube.sensor,
        metadata={**cube.metadata, "removed_bands": int(np.sum(~keep))},
    )


def _parse_envi_header(hdr_path: Path) -> Dict[str, str]:
    text = hdr_path.read_text(encoding="utf-8", errors="ignore")
    header: Dict[str, str] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith(";") or "=" not in line:
            i += 1
            continue
        key, val = line.split("=", 1)
        key = key.strip().lower()
        val = val.strip()
        if "{" in val and "}" not in val:
            parts = [val]
            while "}" not in val and i + 1 < len(lines):
                i += 1
                val = lines[i].strip()
                parts.append(val)
            val = " ".join(parts)
        header[key] = val.strip("{} ")
        i += 1
    return header


def load_envi(hdr_path: str | Path, img_path: Optional[str | Path] = None) -> HyperspectralCube:
    """
    Pure-NumPy ENVI binary cube loader (supports BSQ, BIL, BIP interleaves).

    Compatible with AVIRIS reflectance cubes (e.g., f970619t01p02_r02_sc03.a.rfl)
    and CRISM MTRDR / TRDR cubes exported in ENVI format.
    """
    hdr_path = Path(hdr_path)
    if img_path is None:
        candidates = [
            hdr_path.with_suffix(""),
            hdr_path.with_suffix(".img"),
            hdr_path.with_suffix(".bil"),
            hdr_path.with_suffix(".bip"),
            hdr_path.with_suffix(".bsq"),
            hdr_path.with_suffix(".rfl"),
        ]
        found = [c for c in candidates if c.exists() and c != hdr_path]
        if not found:
            raise FileNotFoundError(f"Could not locate binary image for header: {hdr_path}")
        img_path = found[0]
    else:
        img_path = Path(img_path)

    hdr = _parse_envi_header(hdr_path)
    samples = int(hdr["samples"])
    lines = int(hdr["lines"])
    bands = int(hdr["bands"])
    interleave = hdr.get("interleave", "bsq").lower()
    data_type = int(hdr.get("data type", "4"))
    byte_order = int(hdr.get("byte order", "0"))
    header_offset = int(hdr.get("header offset", "0"))

    dtype_map = {
        1: "u1",
        2: "i2",
        3: "i4",
        4: "f4",
        5: "f8",
        12: "u2",
        13: "u4",
    }
    if data_type not in dtype_map:
        raise ValueError(f"Unsupported ENVI data type: {data_type}")
    endian = ">" if byte_order == 1 else "<"
    dtype = np.dtype(endian + dtype_map[data_type])

    raw = np.fromfile(img_path, dtype=dtype, offset=header_offset)
    expected = lines * samples * bands
    if raw.size < expected:
        raise ValueError(f"ENVI file too small: got {raw.size}, expected {expected}")
    raw = raw[:expected]

    if interleave == "bsq":
        cube = raw.reshape((bands, lines, samples)).transpose(1, 2, 0)
    elif interleave == "bil":
        cube = raw.reshape((lines, bands, samples)).transpose(0, 2, 1)
    elif interleave == "bip":
        cube = raw.reshape((lines, samples, bands))
    else:
        raise ValueError(f"Unsupported ENVI interleave: {interleave}")

    cube = cube.astype(np.float64)
    # Normalize reflectance if integer scaled (e.g., AVIRIS scale factor 10000)
    scale_factor = float(hdr.get("reflectance scale factor", "0"))
    if scale_factor > 1.0:
        cube /= scale_factor
    elif np.nanpercentile(cube, 99) > 2.0:
        cube /= 10000.0
    cube = np.clip(np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.5)

    # Parse wavelengths
    if "wavelength" in hdr:
        wl_vals = [float(x) for x in re.split(r"[,\s]+", hdr["wavelength"]) if x]
        wavelengths = np.array(wl_vals, dtype=np.float64)
        units = hdr.get("wavelength units", "nanometers").lower()
        if "micro" in units or np.nanmax(wavelengths) < 50.0:
            wavelengths *= 1000.0
    else:
        wavelengths = np.linspace(400.0, 2500.0, bands)

    # Apply bad band list (bbl) if present
    if "bbl" in hdr:
        bbl_vals = [int(float(x)) for x in re.split(r"[,\s]+", hdr["bbl"]) if x]
        if len(bbl_vals) == bands:
            mask = np.array(bbl_vals, dtype=bool)
            cube = cube[:, :, mask]
            wavelengths = wavelengths[mask]

    return HyperspectralCube(
        data=cube,
        wavelengths_nm=wavelengths,
        sensor=hdr.get("sensor type", "AVIRIS/ENVI"),
        metadata={"source": str(img_path), "interleave": interleave},
    )


def load_mat_cuprite(mat_path: str | Path) -> HyperspectralCube:
    """
    Load standard MATLAB-format AVIRIS Cuprite datasets (e.g., CupriteS1_R188.mat).

    Supports both (B, N) matrix storage (with nRow/nCol keys) and (H, W, B) 3D cubes.
    """
    mat_path = Path(mat_path)
    mat = loadmat(str(mat_path))
    keys = [k for k in mat.keys() if not k.startswith("__")]

    if "Y" in mat and "nRow" in mat and "nCol" in mat:
        y = np.asarray(mat["Y"], dtype=np.float64)
        n_row = int(np.squeeze(mat["nRow"]))
        n_col = int(np.squeeze(mat["nCol"]))
        if y.shape[1] == n_row * n_col:
            # MATLAB column-major (Fortran) order
            cube = y.T.reshape((n_col, n_row, y.shape[0])).transpose(1, 0, 2)
        else:
            cube = y.reshape((n_row, n_col, -1))
    else:
        # Pick largest 3D numeric array
        arr_3d = [
            np.asarray(mat[k], dtype=np.float64)
            for k in keys
            if isinstance(mat[k], np.ndarray) and mat[k].ndim == 3
        ]
        if not arr_3d:
            raise ValueError(f"No 3D hyperspectral cube or (Y, nRow, nCol) found in {mat_path}")
        cube = max(arr_3d, key=lambda a: a.size)

    if np.nanpercentile(cube, 99) > 2.0:
        max_val = float(np.asarray(mat.get("maxValue", np.nanmax(cube))).ravel()[0])
        scale = 10000.0 if max_val > 2000 else max_val
        cube = cube / scale
    cube = np.clip(np.nan_to_num(cube, nan=0.0), 0.0, 1.5)

    n_bands = cube.shape[2]
    if n_bands == 188:
        wavelengths = aviris_cuprite_188_wavelengths()
    elif n_bands == 224:
        wavelengths = np.linspace(370.0, 2508.0, 224)
    else:
        wavelengths = np.linspace(400.0, 2500.0, n_bands)

    return HyperspectralCube(
        data=cube,
        wavelengths_nm=wavelengths,
        sensor="AVIRIS Cuprite (.mat)",
        metadata={"source": str(mat_path)},
    )


def _parse_enmap_wavelengths_xml(xml_path: Path) -> np.ndarray:
    """Extract band center wavelengths (in nm) from DLR EnMAP L2A METADATA.XML."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    wavelengths = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "wavelengthcenterofband" and elem.text is not None:
            wavelengths.append(float(elem.text.strip()))
    if not wavelengths:
        raise ValueError(f"No wavelengthCenterOfBand entries found in {xml_path}")
    return np.array(wavelengths, dtype=np.float64)


def load_enmap_geotiff(
    tif_path: str | Path,
    metadata_xml: Optional[str | Path] = None,
) -> HyperspectralCube:
    """
    Load DLR EnMAP L2A hyperspectral GeoTIFF product (224 bands, 420-2450 nm).

    Requires optional `rasterio` or `tifffile`. Automatically parses EnMAP
    `*-METADATA.XML` if provided or located alongside the GeoTIFF.
    """
    tif_path = Path(tif_path)
    try:
        import rasterio  # type: ignore

        with rasterio.open(tif_path) as src:
            # rasterio reads (B, H, W)
            arr = src.read().astype(np.float64)
            nodata = src.nodata
        cube = np.transpose(arr, (1, 2, 0))
        if nodata is not None:
            cube[cube == nodata] = 0.0
    except ImportError:
        try:
            import tifffile  # type: ignore

            arr = tifffile.imread(str(tif_path)).astype(np.float64)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D EnMAP cube, got shape {arr.shape}")
            cube = np.transpose(arr, (1, 2, 0)) if arr.shape[0] <= 250 else arr
        except ImportError as exc:
            raise ImportError(
                "Loading EnMAP GeoTIFF requires `rasterio` or `tifffile`. "
                "Install with: pip install rasterio"
            ) from exc

    # EnMAP L2A BOA reflectance scale factor is 10000 (nodata -32768)
    cube[cube < -1000] = 0.0
    if np.nanpercentile(cube, 99) > 2.0:
        cube /= 10000.0
    cube = np.clip(np.nan_to_num(cube, nan=0.0), 0.0, 1.5)

    # Locate EnMAP XML metadata for exact spectral calibration
    if metadata_xml is None:
        xml_candidates = list(tif_path.parent.glob("*METADATA.XML")) + list(
            tif_path.parent.glob("*metadata.xml")
        )
        metadata_xml = xml_candidates[0] if xml_candidates else None

    if metadata_xml is not None and Path(metadata_xml).exists():
        wavelengths = _parse_enmap_wavelengths_xml(Path(metadata_xml))
        if wavelengths.size != cube.shape[2]:
            wavelengths = np.linspace(420.0, 2450.0, cube.shape[2])
    else:
        wavelengths = np.linspace(420.0, 2450.0, cube.shape[2])

    return HyperspectralCube(
        data=cube,
        wavelengths_nm=wavelengths,
        sensor="EnMAP L2A",
        metadata={"source": str(tif_path), "xml": str(metadata_xml) if metadata_xml else None},
    )
