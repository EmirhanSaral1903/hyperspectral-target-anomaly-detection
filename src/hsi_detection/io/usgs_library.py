"""
USGS Spectral Library (SPLIB07) parser and Cuprite/Mars-analog reference spectra.

Provides:
1. Direct parser for official USGS Spectral Library Version 7 ASCII files.
2. Physically grounded analytical reference spectra for key Cuprite / Mars CRISM
   diagnostic minerals (Alunite, Kaolinite, Calcite, Buddingtonite, Muscovite,
   Chalcedony, Jarosite, Montmorillonite) based on published diagnostic VNIR/SWIR
   absorption band centers (Clark et al., 2003; Kokaly et al., 2017; Viviano-Beck et al., 2014).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MineralSpectrum:
    name: str
    wavelengths_nm: np.ndarray
    reflectance: np.ndarray
    formula: str = ""
    mineral_group: str = ""
    diagnostic_bands_nm: List[float] = field(default_factory=list)
    mars_crism_relevance: str = ""
    source: str = "USGS-modeled"


class SpectralLibrary:
    """Collection of mineral reflectance spectra with resampling utilities."""

    def __init__(self, spectra: Optional[Dict[str, MineralSpectrum]] = None) -> None:
        self.spectra: Dict[str, MineralSpectrum] = spectra or {}

    def add(self, spec: MineralSpectrum) -> None:
        self.spectra[spec.name] = spec

    def names(self) -> List[str]:
        return list(self.spectra.keys())

    def get(self, name: str) -> MineralSpectrum:
        return self.spectra[name]

    def resampled_matrix(
        self,
        target_wavelengths_nm: np.ndarray,
        mineral_names: Optional[List[str]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """Return (names, matrix of shape (M, B)) resampled onto target_wavelengths_nm."""
        selected = mineral_names if mineral_names is not None else self.names()
        rows = []
        for name in selected:
            spec = self.spectra[name]
            rows.append(
                resample_spectrum(spec.wavelengths_nm, spec.reflectance, target_wavelengths_nm)
            )
        return selected, np.vstack(rows)

    def save_json(self, path: str | Path) -> None:
        payload = {}
        for name, s in self.spectra.items():
            payload[name] = {
                "name": s.name,
                "wavelengths_nm": np.round(s.wavelengths_nm, 2).tolist(),
                "reflectance": np.round(s.reflectance, 5).tolist(),
                "formula": s.formula,
                "mineral_group": s.mineral_group,
                "diagnostic_bands_nm": s.diagnostic_bands_nm,
                "mars_crism_relevance": s.mars_crism_relevance,
                "source": s.source,
            }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "SpectralLibrary":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        lib = cls()
        for _, item in raw.items():
            lib.add(
                MineralSpectrum(
                    name=item["name"],
                    wavelengths_nm=np.asarray(item["wavelengths_nm"], dtype=np.float64),
                    reflectance=np.asarray(item["reflectance"], dtype=np.float64),
                    formula=item.get("formula", ""),
                    mineral_group=item.get("mineral_group", ""),
                    diagnostic_bands_nm=item.get("diagnostic_bands_nm", []),
                    mars_crism_relevance=item.get("mars_crism_relevance", ""),
                    source=item.get("source", "json"),
                )
            )
        return lib


def resample_spectrum(
    src_wavelengths_nm: np.ndarray,
    src_reflectance: np.ndarray,
    dst_wavelengths_nm: np.ndarray,
) -> np.ndarray:
    """Resample a reference spectrum onto sensor wavelengths via linear interpolation."""
    valid = np.isfinite(src_reflectance) & (src_reflectance > -1e10)
    wl = src_wavelengths_nm[valid]
    refl = src_reflectance[valid]
    order = np.argsort(wl)
    return np.interp(dst_wavelengths_nm, wl[order], refl[order])


def load_usgs_splib07_ascii(
    reflectance_txt: str | Path,
    wavelength_txt: str | Path,
    mineral_name: Optional[str] = None,
) -> MineralSpectrum:
    """Parse an official USGS Spectral Library v7 (splib07a) ASCII spectrum pair."""
    refl_path = Path(reflectance_txt)
    wl_path = Path(wavelength_txt)

    def _read_col(p: Path) -> np.ndarray:
        vals = []
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            s = line.strip()
            if not s:
                continue
            try:
                vals.append(float(s.split()[0]))
            except ValueError:
                continue
        return np.asarray(vals, dtype=np.float64)

    wl = _read_col(wl_path)
    refl = _read_col(refl_path)
    if wl.size != refl.size:
        raise ValueError(f"Wavelength count ({wl.size}) != reflectance count ({refl.size})")

    if np.nanmax(wl) < 50.0:
        wl = wl * 1000.0

    valid = (refl > -1e10) & (wl > 0)
    wl = wl[valid]
    refl = np.clip(refl[valid], 0.0, 1.2)

    name = mineral_name or refl_path.stem
    return MineralSpectrum(
        name=name,
        wavelengths_nm=wl,
        reflectance=refl,
        source=f"USGS SPLIB07 ({refl_path.name})",
    )


def _absorption_band(
    wl: np.ndarray,
    center_nm: float,
    depth: float,
    fwhm_nm: float,
    asymmetry: float = 0.0,
) -> np.ndarray:
    sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    delta = wl - center_nm
    local_sigma = np.where(delta < 0, sigma * (1.0 - asymmetry), sigma * (1.0 + asymmetry))
    local_sigma = np.maximum(local_sigma, 2.0)
    return 1.0 - depth * np.exp(-0.5 * (delta / local_sigma) ** 2)


def _build_mineral_curve(
    wl: np.ndarray,
    continuum_knots: List[Tuple[float, float]],
    bands: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    kx = np.array([k[0] for k in continuum_knots], dtype=np.float64)
    ky = np.array([k[1] for k in continuum_knots], dtype=np.float64)
    refl = np.interp(wl, kx, ky)
    for center, depth, fwhm, asym in bands:
        refl *= _absorption_band(wl, center, depth, fwhm, asym)
    return np.clip(refl, 0.02, 0.98)


def build_cuprite_reference_library(
    wavelengths_nm: Optional[np.ndarray] = None,
) -> SpectralLibrary:
    """Build physically grounded mineral spectral library for Cuprite, NV & Mars analogs."""
    if wavelengths_nm is None:
        wavelengths_nm = np.linspace(370.0, 2500.0, 427)

    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    lib = SpectralLibrary()

    lib.add(MineralSpectrum(
        name="Alunite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.34), (600, 0.56), (1100, 0.72), (1650, 0.70), (2100, 0.64), (2500, 0.42)],
            [(430, 0.12, 65, 0.0), (1426, 0.34, 34, 0.0), (1478, 0.40, 42, 0.1),
             (1762, 0.25, 45, 0.0), (2165, 0.52, 68, -0.15), (2210, 0.22, 36, 0.0),
             (2322, 0.30, 50, 0.0), (2430, 0.18, 60, 0.0)],
        ),
        formula="KAl3(SO4)2(OH)6",
        mineral_group="Sulfate",
        diagnostic_bands_nm=[1478.0, 1762.0, 2165.0, 2322.0],
        mars_crism_relevance="Acid-sulfate alteration (Terra Sirenum, Cross Crater); CRISM BD1750 & BD2165.",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Kaolinite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.42), (650, 0.72), (1200, 0.80), (1700, 0.78), (2100, 0.75), (2500, 0.48)],
            [(1395, 0.28, 22, 0.0), (1414, 0.36, 26, 0.05), (1910, 0.08, 45, 0.0),
             (2163, 0.36, 28, -0.1), (2206, 0.52, 38, 0.15), (2318, 0.14, 34, 0.0),
             (2382, 0.22, 46, 0.0)],
        ),
        formula="Al2Si2O5(OH)4",
        mineral_group="Phyllosilicate (Clay)",
        diagnostic_bands_nm=[1395.0, 1414.0, 2163.0, 2206.0],
        mars_crism_relevance="Aqueous weathering / leaching (Mawrth Vallis, Jezero); CRISM BD2165 & BD2210.",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Calcite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.52), (650, 0.70), (1300, 0.74), (1800, 0.72), (2200, 0.68), (2500, 0.46)],
            [(1875, 0.12, 48, 0.0), (1995, 0.14, 52, 0.0), (2158, 0.12, 42, 0.0),
             (2335, 0.48, 62, -0.22), (2485, 0.35, 70, 0.0)],
        ),
        formula="CaCO3",
        mineral_group="Carbonate",
        diagnostic_bands_nm=[1875.0, 1995.0, 2335.0, 2485.0],
        mars_crism_relevance="Carbonate deposits (Jezero Crater marginal carbonates, Nili Fossae); CRISM BDCARB.",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Muscovite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.36), (700, 0.60), (1300, 0.68), (1800, 0.66), (2120, 0.64), (2500, 0.45)],
            [(1412, 0.30, 32, 0.0), (2202, 0.46, 44, 0.05),
             (2348, 0.32, 48, 0.0), (2438, 0.24, 46, 0.0)],
        ),
        formula="KAl2(AlSi3O10)(OH)2",
        mineral_group="Phyllosilicate (Mica)",
        diagnostic_bands_nm=[1412.0, 2202.0, 2348.0, 2438.0],
        mars_crism_relevance="High-grade hydrothermal phyllosilicates (CRISM BD2210 + BD2355).",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Chalcedony",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.46), (650, 0.62), (1200, 0.66), (1750, 0.64), (2100, 0.60), (2500, 0.48)],
            [(1415, 0.22, 65, 0.15), (1910, 0.28, 75, 0.15), (2225, 0.24, 110, 0.20)],
        ),
        formula="SiO2·nH2O",
        mineral_group="Silicate (Hydrated Silica)",
        diagnostic_bands_nm=[1415.0, 1910.0, 2225.0],
        mars_crism_relevance="Hydrothermal hydrated silica (Gusev Home Plate, Noctis Labyrinthus); CRISM BD2210_2.",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Buddingtonite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.38), (650, 0.58), (1250, 0.66), (1750, 0.63), (2000, 0.59), (2500, 0.44)],
            [(1560, 0.14, 50, 0.0), (2020, 0.26, 52, 0.0),
             (2118, 0.48, 72, 0.18), (2215, 0.12, 40, 0.0)],
        ),
        formula="(NH4)AlSi3O8",
        mineral_group="Tectosilicate (Ammonium Feldspar)",
        diagnostic_bands_nm=[1560.0, 2020.0, 2118.0],
        mars_crism_relevance="Classic AVIRIS Cuprite benchmark target; NH4-bearing astrobiology analog (Ceres/Mars).",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Jarosite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.10), (520, 0.34), (720, 0.56), (1300, 0.62), (1750, 0.60), (2150, 0.55), (2500, 0.34)],
            [(433, 0.42, 42, 0.0), (915, 0.38, 180, 0.1), (1472, 0.28, 38, 0.0),
             (1852, 0.22, 45, 0.0), (2265, 0.46, 54, 0.05), (2410, 0.24, 55, 0.0)],
        ),
        formula="KFe3(SO4)2(OH)6",
        mineral_group="Sulfate (Fe-bearing)",
        diagnostic_bands_nm=[433.0, 915.0, 1852.0, 2265.0],
        mars_crism_relevance="Key Mars acid-sulfate mineral (Meridiani Planum, Mawrth Vallis); CRISM BD2265.",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))
    lib.add(MineralSpectrum(
        name="Montmorillonite",
        wavelengths_nm=wl.copy(),
        reflectance=_build_mineral_curve(
            wl,
            [(370, 0.38), (680, 0.64), (1250, 0.72), (1750, 0.69), (2100, 0.65), (2500, 0.45)],
            [(1412, 0.34, 42, 0.15), (1908, 0.46, 65, 0.18), (2208, 0.34, 48, 0.12)],
        ),
        formula="(Na,Ca)0.33(Al,Mg)2Si4O10(OH)2·nH2O",
        mineral_group="Phyllosilicate (Smectite)",
        diagnostic_bands_nm=[1412.0, 1908.0, 2208.0],
        mars_crism_relevance="Widespread Noachian Al-smectite on Mars (CRISM BD1900_2 & BD2210).",
        source="USGS-calibrated analytical model (Clark et al. 2003 / SPLIB07)",
    ))

    return lib
