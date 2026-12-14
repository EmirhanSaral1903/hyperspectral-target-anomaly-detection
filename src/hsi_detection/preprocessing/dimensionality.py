"""Dimensionality reduction for hyperspectral imagery: PCA and MNF (Green et al., 1988)."""

from __future__ import annotations

from typing import Optional

import numpy as np


class PCATransform:
    """Principal Component Analysis for hyperspectral cubes (H, W, B)."""

    def __init__(self, n_components: Optional[int] = None) -> None:
        self.n_components = n_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.eigenvalues_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, cube: np.ndarray) -> "PCATransform":
        x = cube.reshape(-1, cube.shape[-1]) if cube.ndim == 3 else np.asarray(cube, dtype=np.float64)
        self.mean_ = np.mean(x, axis=0)
        xc = x - self.mean_
        cov = (xc.T @ xc) / max(xc.shape[0] - 1, 1)

        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        k = self.n_components if self.n_components is not None else eigvecs.shape[1]
        k = min(k, eigvecs.shape[1])

        self.eigenvalues_ = eigvals
        self.explained_variance_ratio_ = eigvals / (np.sum(eigvals) + 1e-15)
        self.components_ = eigvecs[:, :k]
        return self

    def transform(self, cube: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCATransform must be fitted before transform().")
        orig_shape = cube.shape
        x = cube.reshape(-1, orig_shape[-1]) if cube.ndim == 3 else cube
        proj = (x - self.mean_) @ self.components_
        if cube.ndim == 3:
            return proj.reshape(orig_shape[0], orig_shape[1], self.components_.shape[1])
        return proj

    def inverse_transform(self, scores: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCATransform must be fitted before inverse_transform().")
        orig_shape = scores.shape
        z = scores.reshape(-1, orig_shape[-1]) if scores.ndim == 3 else scores
        rec = z @ self.components_.T + self.mean_
        if scores.ndim == 3:
            return rec.reshape(orig_shape[0], orig_shape[1], self.mean_.shape[0])
        return rec

    def fit_transform(self, cube: np.ndarray) -> np.ndarray:
        return self.fit(cube).transform(cube)


class MNFTransform:
    """Minimum Noise Fraction (MNF) Transform (Green et al., 1988)."""

    def __init__(
        self,
        n_components: Optional[int] = None,
        noise_method: str = "isotropic",
        reg_eps: float = 1e-8,
    ) -> None:
        self.n_components = n_components
        self.noise_method = noise_method
        self.reg_eps = reg_eps
        self.mean_: Optional[np.ndarray] = None
        self.noise_cov_: Optional[np.ndarray] = None
        self.forward_matrix_: Optional[np.ndarray] = None
        self.inverse_matrix_: Optional[np.ndarray] = None
        self.eigenvalues_: Optional[np.ndarray] = None
        self.snr_estimate_: Optional[np.ndarray] = None

    def _estimate_noise_covariance(self, cube: np.ndarray) -> np.ndarray:
        if cube.ndim != 3:
            raise ValueError("MNF requires a 3D hyperspectral cube (H, W, B).")
        dh = (cube[:, 1:, :] - cube[:, :-1, :]).reshape(-1, cube.shape[2])
        dv = (cube[1:, :, :] - cube[:-1, :, :]).reshape(-1, cube.shape[2])

        if self.noise_method == "horizontal":
            cov_n = (dh.T @ dh) / (2.0 * max(dh.shape[0] - 1, 1))
        elif self.noise_method == "vertical":
            cov_n = (dv.T @ dv) / (2.0 * max(dv.shape[0] - 1, 1))
        else:
            cov_h = (dh.T @ dh) / (2.0 * max(dh.shape[0] - 1, 1))
            cov_v = (dv.T @ dv) / (2.0 * max(dv.shape[0] - 1, 1))
            cov_n = 0.5 * (cov_h + cov_v)
        return 0.5 * (cov_n + cov_n.T)

    def fit(self, cube: np.ndarray) -> "MNFTransform":
        h, w, b = cube.shape
        x = cube.reshape(-1, b).astype(np.float64)
        self.mean_ = np.mean(x, axis=0)
        xc = x - self.mean_

        cov_n = self._estimate_noise_covariance(cube)
        self.noise_cov_ = cov_n
        eig_n, vec_n = np.linalg.eigh(cov_n)
        floor = self.reg_eps * max(float(np.max(eig_n)), 1.0)
        eig_n_safe = np.maximum(eig_n, floor)

        whitening = vec_n @ np.diag(1.0 / np.sqrt(eig_n_safe))
        unwhitening = np.diag(np.sqrt(eig_n_safe)) @ vec_n.T

        y = xc @ whitening
        cov_y = (y.T @ y) / max(y.shape[0] - 1, 1)
        cov_y = 0.5 * (cov_y + cov_y.T)

        eig_y, vec_y = np.linalg.eigh(cov_y)
        order = np.argsort(eig_y)[::-1]
        eig_y = np.maximum(eig_y[order], 0.0)
        vec_y = vec_y[:, order]

        k = self.n_components if self.n_components is not None else b
        k = min(k, b)

        self.eigenvalues_ = eig_y
        self.snr_estimate_ = np.maximum(eig_y - 1.0, 0.0)
        self.forward_matrix_ = whitening @ vec_y[:, :k]
        self.inverse_matrix_ = vec_y[:, :k].T @ unwhitening
        return self

    def transform(self, cube: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.forward_matrix_ is None:
            raise RuntimeError("MNFTransform must be fitted before transform().")
        h, w, b = cube.shape
        z = (cube.reshape(-1, b) - self.mean_) @ self.forward_matrix_
        return z.reshape(h, w, self.forward_matrix_.shape[1])

    def inverse_transform(self, mnf_cube: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.inverse_matrix_ is None:
            raise RuntimeError("MNFTransform must be fitted before inverse_transform().")
        h, w, k = mnf_cube.shape
        rec = mnf_cube.reshape(-1, k) @ self.inverse_matrix_ + self.mean_
        return rec.reshape(h, w, self.mean_.shape[0])

    def denoise(self, cube: np.ndarray, n_components: Optional[int] = None) -> np.ndarray:
        if n_components is not None:
            self.n_components = n_components
        self.fit(cube)
        return self.inverse_transform(self.transform(cube))
