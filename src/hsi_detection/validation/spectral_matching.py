"""USGS Spectral Library validation metrics (SAM, Pearson r, SID, SWIR CR correlation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..io.usgs_library import SpectralLibrary
from ..preprocessing.continuum import continuum_removal


@dataclass
class EndmemberMatch:
    endmember_idx: int
    matched_mineral: str
    sam_deg: float
    pearson_r: float
    sid: float
    cr_swir_r: float
    mineral_group: str
    mars_crism_relevance: str
    confident: bool = True

    @property
    def label(self) -> str:
        """Display name; endmembers without a credible library match are flagged."""
        return self.matched_mineral if self.confident else f"Unmatched (~{self.matched_mineral}?)"


def spectral_angle_deg(s1: np.ndarray, s2: np.ndarray) -> float:
    a, b = np.asarray(s1, dtype=np.float64).ravel(), np.asarray(s2, dtype=np.float64).ravel()
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-15)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / denom, -1.0, 1.0))))


def pearson_correlation(s1: np.ndarray, s2: np.ndarray) -> float:
    a, b = np.asarray(s1, dtype=np.float64).ravel(), np.asarray(s2, dtype=np.float64).ravel()
    ac, bc = a - np.mean(a), b - np.mean(b)
    return float(np.dot(ac, bc) / max(float(np.linalg.norm(ac) * np.linalg.norm(bc)), 1e-15))


def spectral_information_divergence(s1: np.ndarray, s2: np.ndarray, eps: float = 1e-12) -> float:
    a = np.maximum(np.asarray(s1, dtype=np.float64).ravel(), eps)
    b = np.maximum(np.asarray(s2, dtype=np.float64).ravel(), eps)
    p, q = a / np.sum(a), b / np.sum(b)
    return float(np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))


def continuum_removed_swir_correlation(
    wavelengths_nm: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    swir_min_nm: float = 1950.0,
    swir_max_nm: float = 2480.0,
) -> float:
    mask = (wavelengths_nm >= swir_min_nm) & (wavelengths_nm <= swir_max_nm)
    if np.sum(mask) < 5:
        mask = np.ones_like(wavelengths_nm, dtype=bool)
    wl_sub = wavelengths_nm[mask]
    return pearson_correlation(continuum_removal(wl_sub, s1[mask]), continuum_removal(wl_sub, s2[mask]))


def match_endmembers_to_library(
    extracted_endmembers: np.ndarray,
    wavelengths_nm: np.ndarray,
    library: SpectralLibrary,
    unique_assignment: bool = True,
    max_sam_deg: Optional[float] = 10.0,
) -> List[EndmemberMatch]:
    """Assign each extracted endmember to a library mineral.

    Endmembers whose best assignment exceeds ``max_sam_deg`` (e.g. man-made
    outliers or minerals missing from the library) are returned with
    ``confident=False`` instead of being silently labelled as a mineral.
    """
    lib_names, lib_mat = library.resampled_matrix(wavelengths_nm)
    p, m = extracted_endmembers.shape[0], lib_mat.shape[0]

    sam_mat = np.zeros((p, m))
    r_mat = np.zeros((p, m))
    sid_mat = np.zeros((p, m))
    cr_mat = np.zeros((p, m))

    for i in range(p):
        for j in range(m):
            sam_mat[i, j] = spectral_angle_deg(extracted_endmembers[i], lib_mat[j])
            r_mat[i, j] = pearson_correlation(extracted_endmembers[i], lib_mat[j])
            sid_mat[i, j] = spectral_information_divergence(extracted_endmembers[i], lib_mat[j])
            cr_mat[i, j] = continuum_removed_swir_correlation(wavelengths_nm, extracted_endmembers[i], lib_mat[j])

    cost = (sam_mat / 90.0) + 0.8 * (1.0 - cr_mat)
    if unique_assignment and m >= p:
        row_ind, col_ind = linear_sum_assignment(cost)
    else:
        row_ind, col_ind = np.arange(p), np.argmin(cost, axis=1)

    results: List[EndmemberMatch] = []
    for i, j in zip(row_ind, col_ind):
        name = lib_names[int(j)]
        spec = library.get(name)
        results.append(EndmemberMatch(
            endmember_idx=int(i),
            matched_mineral=name,
            sam_deg=float(sam_mat[i, j]),
            pearson_r=float(r_mat[i, j]),
            sid=float(sid_mat[i, j]),
            cr_swir_r=float(cr_mat[i, j]),
            mineral_group=spec.mineral_group,
            mars_crism_relevance=spec.mars_crism_relevance,
            confident=max_sam_deg is None or float(sam_mat[i, j]) <= max_sam_deg,
        ))
    return results
