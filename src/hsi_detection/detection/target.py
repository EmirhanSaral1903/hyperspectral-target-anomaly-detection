"""Hyperspectral Target Detection: SMF (AMF), ACE (ASD/CFAR), CEM (MVDR/Capon), SAM."""

from __future__ import annotations

import numpy as np


def _regularized_covariance(x: np.ndarray, reg_alpha: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    xc = x - mu
    cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
    cov = 0.5 * (cov + cov.T)
    b = cov.shape[0]
    avg_var = float(np.trace(cov)) / max(b, 1)
    cov_reg = (1.0 - reg_alpha) * cov + reg_alpha * max(avg_var, 1e-12) * np.eye(b)
    return mu, cov_reg


def _regularized_correlation(x: np.ndarray, reg_alpha: float = 1e-4) -> np.ndarray:
    r_mat = (x.T @ x) / max(x.shape[0], 1)
    r_mat = 0.5 * (r_mat + r_mat.T)
    b = r_mat.shape[0]
    avg_pow = float(np.trace(r_mat)) / max(b, 1)
    return (1.0 - reg_alpha) * r_mat + reg_alpha * max(avg_pow, 1e-12) * np.eye(b)


def spectral_matched_filter(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    reg_alpha: float = 1e-4,
    variance_normalized: bool = True,
) -> np.ndarray:
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    d = np.asarray(target_spectrum, dtype=np.float64).ravel()

    mu, cov = _regularized_covariance(x, reg_alpha=reg_alpha)
    xc, dc = x - mu, d - mu
    sigma_inv_d = np.linalg.solve(cov, dc)
    denom = max(float(dc @ sigma_inv_d), 1e-15)
    num = xc @ sigma_inv_d
    scores = num / np.sqrt(denom) if variance_normalized else num / denom
    return scores.reshape(h, w)


def ace_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    reg_alpha: float = 1e-4,
    signed: bool = True,
) -> np.ndarray:
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    d = np.asarray(target_spectrum, dtype=np.float64).ravel()

    mu, cov = _regularized_covariance(x, reg_alpha=reg_alpha)
    xc, dc = x - mu, d - mu

    chol = np.linalg.cholesky(cov)
    d_white = np.linalg.solve(chol, dc)
    x_white = np.linalg.solve(chol, xc.T).T

    dot = x_white @ d_white
    d_norm_sq = max(float(d_white @ d_white), 1e-15)
    x_norm_sq = np.maximum(np.sum(x_white ** 2, axis=1), 1e-15)

    scores = dot / np.sqrt(d_norm_sq * x_norm_sq) if signed else (dot ** 2) / (d_norm_sq * x_norm_sq)
    return scores.reshape(h, w)


def cem_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    reg_alpha: float = 1e-4,
) -> np.ndarray:
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    d = np.asarray(target_spectrum, dtype=np.float64).ravel()

    r_mat = _regularized_correlation(x, reg_alpha=reg_alpha)
    r_inv_d = np.linalg.solve(r_mat, d)
    denom = float(d @ r_inv_d)
    weights = r_inv_d / (denom if abs(denom) >= 1e-15 else 1e-15)
    return (x @ weights).reshape(h, w)


def sam_detector(
    cube: np.ndarray,
    target_spectrum: np.ndarray,
    return_similarity: bool = True,
) -> np.ndarray:
    h, w, b = cube.shape
    x = cube.reshape(-1, b).astype(np.float64)
    d = np.asarray(target_spectrum, dtype=np.float64).ravel()
    cos_sim = np.clip((x @ d) / (np.maximum(np.linalg.norm(x, axis=1), 1e-15) * max(float(np.linalg.norm(d)), 1e-15)), -1.0, 1.0)
    return (cos_sim if return_similarity else np.arccos(cos_sim)).reshape(h, w)
