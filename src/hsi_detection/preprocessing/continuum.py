"""Convex-hull Continuum Removal and diagnostic absorption Band Depth (BD)."""

from __future__ import annotations

import numpy as np


def _upper_convex_hull_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    if n <= 2:
        return y.copy()
    hull: list[int] = []
    for i in range(n):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (x[i2] - x[i1]) * (y[i] - y[i1]) - (y[i2] - y[i1]) * (x[i] - x[i1])
            if cross >= 0.0:
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


def continuum_removal(
    wavelengths_nm: np.ndarray,
    spectra: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    wl = np.asarray(wavelengths_nm, dtype=np.float64)
    arr = np.asarray(spectra, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]

    order = np.argsort(wl)
    wl_sorted = wl[order]
    out = np.empty_like(arr)

    for idx in range(arr.shape[0]):
        spec = arr[idx, order]
        cont = _upper_convex_hull_1d(wl_sorted, spec)
        cr = np.clip(spec / np.maximum(cont, eps), 0.0, 1.0)
        inv = np.empty_like(cr)
        inv[order] = cr
        out[idx] = inv

    return out[0] if squeeze else out


def band_depth(
    wavelengths_nm: np.ndarray,
    spectrum: np.ndarray,
    center_nm: float,
    window_nm: float = 25.0,
) -> float:
    cr = continuum_removal(wavelengths_nm, spectrum)
    mask = np.abs(wavelengths_nm - center_nm) <= window_nm
    if not np.any(mask):
        idx = int(np.argmin(np.abs(wavelengths_nm - center_nm)))
        return float(1.0 - cr[idx])
    return float(1.0 - np.min(cr[mask]))
