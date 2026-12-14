"""Endmember extraction algorithms: VCA (Nascimento & Bioucas-Dias, 2005) and N-FINDR (Winter, 1999)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class EndmemberResult:
    endmembers: np.ndarray
    indices: np.ndarray
    method: str
    metadata: dict


def _to_2d(cube_or_matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(cube_or_matrix, dtype=np.float64)
    if arr.ndim == 3:
        return arr.reshape(-1, arr.shape[2])
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected 2D (N, B) or 3D (H, W, B) array, got shape {arr.shape}")


def _estimate_snr(r: np.ndarray, r_m: np.ndarray, x: np.ndarray) -> float:
    l_bands, n_pixels = r.shape
    p_dim = x.shape[0]
    p_y = np.sum(r ** 2) / n_pixels
    p_x = np.sum(x ** 2) / n_pixels + float(np.sum(r_m ** 2))
    num = p_x - (p_dim / l_bands) * p_y
    den = p_y - p_x
    if den <= 1e-15 or num <= 1e-15:
        return 40.0
    return float(10.0 * np.log10(num / den))


def vca(
    cube_or_matrix: np.ndarray,
    num_endmembers: int,
    snr_input: Optional[float] = None,
    seed: int = 42,
) -> EndmemberResult:
    """Vertex Component Analysis (Nascimento & Bioucas-Dias, IEEE TGRS 2005)."""
    rng = np.random.default_rng(seed)
    x_nb = _to_2d(cube_or_matrix)
    n_pixels, l_bands = x_nb.shape
    p = int(num_endmembers)
    if p < 2 or p > min(l_bands, n_pixels):
        raise ValueError(f"num_endmembers={p} out of valid range [2, {min(l_bands, n_pixels)}]")

    r = x_nb.T
    r_m = np.mean(r, axis=1, keepdims=True)
    r_o = r - r_m

    cov = (r_o @ r_o.T) / n_pixels
    eigvals, eigvecs = np.linalg.eigh(cov)
    u_d = eigvecs[:, np.argsort(eigvals)[::-1][:p]]
    x_p = u_d.T @ r_o

    snr_est = snr_input if snr_input is not None else _estimate_snr(r, r_m, x_p)
    snr_th = 15.0 + 10.0 * np.log10(p)

    if snr_est < snr_th:
        u_d = u_d[:, : p - 1]
        x_p = u_d.T @ r_o
        c = float(np.sqrt(np.max(np.sum(x_p ** 2, axis=0))))
        y = np.vstack([x_p, np.full((1, n_pixels), c)])
        branch = "affine_low_snr"
    else:
        r_corr = (r @ r.T) / n_pixels
        ev_c, ec_c = np.linalg.eigh(r_corr)
        u_d = ec_c[:, np.argsort(ev_c)[::-1][:p]]
        x_p = u_d.T @ r
        u_mean = np.mean(x_p, axis=1, keepdims=True)
        denom = u_mean.T @ x_p
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        y = x_p / denom
        branch = "projective_high_snr"

    indices = np.zeros(p, dtype=np.int64)
    a_mat = np.zeros((p, p), dtype=np.float64)
    a_mat[p - 1, 0] = 1.0

    for i in range(p):
        w = rng.standard_normal((p, 1))
        a_sub = a_mat[:, : i + 1]
        f = w - a_sub @ np.linalg.pinv(a_sub) @ w
        norm_f = float(np.linalg.norm(f))
        if norm_f < 1e-12:
            f = rng.standard_normal((p, 1))
            norm_f = float(np.linalg.norm(f))
        f /= norm_f
        idx = int(np.argmax(np.abs((f.T @ y).ravel())))
        indices[i] = idx
        a_mat[:, i] = y[:, idx]

    return EndmemberResult(
        endmembers=x_nb[indices].copy(),
        indices=indices,
        method="VCA",
        metadata={"snr_estimated_db": snr_est, "snr_threshold_db": snr_th, "branch": branch},
    )


def nfindr(
    cube_or_matrix: np.ndarray,
    num_endmembers: int,
    max_iter: int = 10,
    seed: int = 42,
) -> EndmemberResult:
    """N-FINDR Endmember Extraction (Winter, SPIE 1999) with fast inverse-row updates."""
    rng = np.random.default_rng(seed)
    x_nb = _to_2d(cube_or_matrix)
    n_pixels, l_bands = x_nb.shape
    p = int(num_endmembers)
    if p < 2 or p > min(l_bands, n_pixels):
        raise ValueError(f"num_endmembers={p} out of valid range [2, {min(l_bands, n_pixels)}]")

    xc = x_nb - np.mean(x_nb, axis=0)
    cov = (xc.T @ xc) / max(n_pixels - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    proj = xc @ eigvecs[:, np.argsort(eigvals)[::-1][: p - 1]]
    v_all = np.vstack([np.ones((1, n_pixels), dtype=np.float64), proj.T])

    indices = rng.choice(n_pixels, size=p, replace=False)
    e_mat = v_all[:, indices].copy()
    for _ in range(20):
        if abs(np.linalg.det(e_mat)) > 1e-12:
            break
        indices = rng.choice(n_pixels, size=p, replace=False)
        e_mat = v_all[:, indices].copy()

    iterations_used = 0
    for it in range(max_iter):
        iterations_used = it + 1
        changed = False
        for j in range(p):
            try:
                e_inv = np.linalg.inv(e_mat)
            except np.linalg.LinAlgError:
                e_inv = np.linalg.pinv(e_mat)
            ratios = np.abs(e_inv[j, :] @ v_all)
            best_idx = int(np.argmax(ratios))
            if ratios[best_idx] > 1.0 + 1e-9 and best_idx not in indices:
                indices[j] = best_idx
                e_mat[:, j] = v_all[:, best_idx]
                changed = True
        if not changed:
            break

    volume = float(abs(np.linalg.det(e_mat))) / float(math.factorial(p - 1))
    return EndmemberResult(
        endmembers=x_nb[indices].copy(),
        indices=indices,
        method="N-FINDR",
        metadata={"iterations": iterations_used, "simplex_volume": volume},
    )
