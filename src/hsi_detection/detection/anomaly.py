"""Hyperspectral Anomaly Detection: Global RX and Dual-Window Local RX (Radar CA-CFAR dual)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import chi2

from ..preprocessing.dimensionality import PCATransform
from .target import _regularized_covariance


def rx_cfar_threshold(num_bands: int, pfa: float) -> float:
    if not (0.0 < pfa < 1.0):
        raise ValueError(f"pfa must be in (0, 1), got {pfa}")
    return float(chi2.isf(pfa, df=num_bands))


def global_rx(cube: np.ndarray, reg_alpha: float = 1e-4) -> np.ndarray:
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    mu, cov = _regularized_covariance(x, reg_alpha=reg_alpha)
    chol = np.linalg.cholesky(cov)
    whitened = np.linalg.solve(chol, (x - mu).T).T
    return np.sum(whitened ** 2, axis=1).reshape(h, w)


def local_rx(
    cube: np.ndarray,
    inner_window: int = 5,
    outer_window: int = 15,
    reg_alpha: float = 1e-2,
    pca_components: Optional[int] = 10,
) -> np.ndarray:
    if inner_window % 2 == 0 or outer_window % 2 == 0:
        raise ValueError("inner_window and outer_window must be odd integers.")
    if outer_window <= inner_window:
        raise ValueError("outer_window must be strictly larger than inner_window.")

    h, w, b = cube.shape
    work_cube = (
        PCATransform(n_components=pca_components).fit_transform(cube)
        if (pca_components is not None and pca_components < b)
        else cube.astype(np.float64)
    )
    b_eff = work_cube.shape[2]
    r_out, r_in = outer_window // 2, inner_window // 2
    padded = np.pad(work_cube, ((r_out, r_out), (r_out, r_out), (0, 0)), mode="reflect")

    annulus = np.ones((outer_window, outer_window), dtype=bool)
    annulus[r_out - r_in : r_out + r_in + 1, r_out - r_in : r_out + r_in + 1] = False
    n_bg = int(np.sum(annulus))
    eye_b = np.eye(b_eff, dtype=np.float64)

    scores = np.zeros((h, w), dtype=np.float64)
    for r in range(h):
        for c in range(w):
            bg = padded[r : r + outer_window, c : c + outer_window, :][annulus]
            mu_loc = np.mean(bg, axis=0)
            bg_c = bg - mu_loc
            cov_loc = (bg_c.T @ bg_c) / max(n_bg - 1, 1)
            avg_var = float(np.trace(cov_loc)) / max(b_eff, 1)
            cov_reg = (1.0 - reg_alpha) * cov_loc + reg_alpha * max(avg_var, 1e-12) * eye_b
            diff = work_cube[r, c, :] - mu_loc
            scores[r, c] = float(diff @ np.linalg.solve(cov_reg, diff))
    return scores
