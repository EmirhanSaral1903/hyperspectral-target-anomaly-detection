"""Linear Spectral Unmixing (Abundance Estimation): UCLS, NCLS, and FCLS."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    n, p = v.shape
    u = np.sort(v, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, p + 1, dtype=np.float64)[np.newaxis, :]
    rho = np.sum(u - cssv / ind > 0, axis=1) - 1
    theta = cssv[np.arange(n), rho] / (rho + 1.0)
    return np.maximum(v - theta[:, np.newaxis], 0.0)


def ucls(cube_or_matrix: np.ndarray, endmembers: np.ndarray) -> np.ndarray:
    is_cube = cube_or_matrix.ndim == 3
    x = cube_or_matrix.reshape(-1, cube_or_matrix.shape[-1]) if is_cube else cube_or_matrix
    m = np.asarray(endmembers, dtype=np.float64)
    pinv_m = np.linalg.pinv(m @ m.T) @ m
    abundances = x @ pinv_m.T
    if is_cube:
        return abundances.reshape(cube_or_matrix.shape[0], cube_or_matrix.shape[1], m.shape[0])
    return abundances


def ncls(
    cube_or_matrix: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> np.ndarray:
    is_cube = cube_or_matrix.ndim == 3
    x = cube_or_matrix.reshape(-1, cube_or_matrix.shape[-1]) if is_cube else np.asarray(cube_or_matrix, dtype=np.float64)
    m = np.asarray(endmembers, dtype=np.float64)
    g = m @ m.T
    xm = x @ m.T
    step = 1.0 / (float(np.linalg.norm(g, ord=2)) + 1e-12)

    a = np.maximum(ucls(x, m), 0.0)
    y = a.copy()
    t = 1.0
    for _ in range(max_iter):
        a_next = np.maximum(y - step * (y @ g - xm), 0.0)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = a_next + ((t - 1.0) / t_next) * (a_next - a)
        if float(np.max(np.abs(a_next - a))) < tol:
            a = a_next
            break
        a, t = a_next, t_next

    if is_cube:
        return a.reshape(cube_or_matrix.shape[0], cube_or_matrix.shape[1], m.shape[0])
    return a


def fcls(
    cube_or_matrix: np.ndarray,
    endmembers: np.ndarray,
    max_iter: int = 400,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    is_cube = cube_or_matrix.ndim == 3
    x = cube_or_matrix.reshape(-1, cube_or_matrix.shape[-1]) if is_cube else np.asarray(cube_or_matrix, dtype=np.float64)
    m = np.asarray(endmembers, dtype=np.float64)
    g = m @ m.T
    xm = x @ m.T
    step = 1.0 / (float(np.linalg.norm(g, ord=2)) + 1e-12)

    a = _project_onto_simplex(ucls(x, m))
    y = a.copy()
    t = 1.0
    for _ in range(max_iter):
        a_next = _project_onto_simplex(y - step * (y @ g - xm))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = a_next + ((t - 1.0) / t_next) * (a_next - a)
        if float(np.max(np.abs(a_next - a))) < tol:
            a = a_next
            break
        a, t = a_next, t_next

    rmse = float(np.sqrt(np.mean((x - a @ m) ** 2)))
    if is_cube:
        return a.reshape(cube_or_matrix.shape[0], cube_or_matrix.shape[1], m.shape[0]), rmse
    return a, rmse
