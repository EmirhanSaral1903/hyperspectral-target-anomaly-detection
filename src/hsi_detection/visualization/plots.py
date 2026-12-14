"""Publication-quality visualization routines for hyperspectral analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..io.usgs_library import SpectralLibrary
from ..preprocessing.continuum import continuum_removal
from ..preprocessing.dimensionality import MNFTransform, PCATransform
from ..validation.metrics import ROCResult
from ..validation.spectral_matching import EndmemberMatch


def _stretch_rgb(img: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    out = np.zeros_like(img, dtype=np.float64)
    for c in range(3):
        ch = img[:, :, c]
        lo, hi = np.percentile(ch, [low_pct, high_pct])
        out[:, :, c] = np.clip((ch - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return out


def plot_scene_overview(
    cube: np.ndarray,
    wavelengths_nm: np.ndarray,
    save_path: str | Path,
    target_mask: Optional[np.ndarray] = None,
    anomaly_mask: Optional[np.ndarray] = None,
) -> None:
    b_r = int(np.argmin(np.abs(wavelengths_nm - 660.0)))
    b_g = int(np.argmin(np.abs(wavelengths_nm - 550.0)))
    b_b = int(np.argmin(np.abs(wavelengths_nm - 470.0)))
    rgb_vnir = _stretch_rgb(cube[:, :, [b_r, b_g, b_b]])

    s_r = int(np.argmin(np.abs(wavelengths_nm - 2100.0)))
    s_g = int(np.argmin(np.abs(wavelengths_nm - 2205.0)))
    s_b = int(np.argmin(np.abs(wavelengths_nm - 2335.0)))
    rgb_swir = _stretch_rgb(cube[:, :, [s_r, s_g, s_b]])

    ncols = 3 if (target_mask is not None or anomaly_mask is not None) else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.6), dpi=150)

    axes[0].imshow(rgb_vnir)
    axes[0].set_title("VNIR RGB (660 / 550 / 470 nm)")
    axes[0].axis("off")

    axes[1].imshow(rgb_swir)
    axes[1].set_title("SWIR False Color (2100 / 2205 / 2335 nm)")
    axes[1].axis("off")

    if ncols == 3:
        overlay = rgb_swir.copy()
        if target_mask is not None:
            overlay[target_mask] = [0.0, 1.0, 0.2]
        if anomaly_mask is not None:
            overlay[anomaly_mask] = [1.0, 0.1, 0.1]
        axes[2].imshow(overlay)
        axes[2].set_title("Ground Truth (Green: Target, Red: Anomaly)")
        axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_mnf_comparison(
    pca: PCATransform,
    mnf: MNFTransform,
    pca_scores: np.ndarray,
    mnf_scores: np.ndarray,
    save_path: str | Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), dpi=150)

    k_show = min(25, len(pca.explained_variance_ratio_))
    ax = axes[0, 0]
    ax.semilogy(np.arange(1, k_show + 1), pca.explained_variance_ratio_[:k_show], "o-", ms=4, color="#1f77b4")
    ax.set_title("PCA Explained Variance Ratio")
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance Ratio (log)")
    ax.grid(True, alpha=0.3)

    for i in range(3):
        axes[0, i + 1].imshow(pca_scores[:, :, i], cmap="viridis")
        axes[0, i + 1].set_title(f"PCA Band {i + 1}")
        axes[0, i + 1].axis("off")

    k_mnf = min(25, len(mnf.eigenvalues_))
    ax = axes[1, 0]
    ax.semilogy(np.arange(1, k_mnf + 1), mnf.eigenvalues_[:k_mnf], "s-", ms=4, color="#d62728")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="Noise floor (λ=1)")
    ax.set_title("MNF Eigenvalues (λ = 1 + SNR)")
    ax.set_xlabel("MNF Band")
    ax.set_ylabel("Eigenvalue (log)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    for i in range(3):
        axes[1, i + 1].imshow(mnf_scores[:, :, i], cmap="magma")
        snr_val = mnf.snr_estimate_[i] if mnf.snr_estimate_ is not None else 0.0
        axes[1, i + 1].set_title(f"MNF Band {i + 1} (SNR≈{snr_val:.1f})")
        axes[1, i + 1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_endmembers_vs_usgs(
    wavelengths_nm: np.ndarray,
    extracted_endmembers: np.ndarray,
    matches: List[EndmemberMatch],
    library: SpectralLibrary,
    method_name: str,
    save_path: str | Path,
) -> None:
    p = len(matches)
    fig, axes = plt.subplots(p, 2, figsize=(12.5, 2.7 * p), dpi=150)
    if p == 1:
        axes = axes[np.newaxis, :]

    swir_mask = (wavelengths_nm >= 1950.0) & (wavelengths_nm <= 2480.0)
    wl_swir = wavelengths_nm[swir_mask]

    for row, m in enumerate(matches):
        em = extracted_endmembers[m.endmember_idx]
        ref_spec = library.get(m.matched_mineral)
        ref = np.interp(wavelengths_nm, ref_spec.wavelengths_nm, ref_spec.reflectance)
        scale = float(np.dot(em, ref) / max(np.dot(em, em), 1e-12))

        ax_full = axes[row, 0]
        ax_full.plot(wavelengths_nm, ref, label=f"USGS {m.matched_mineral}", color="#1f77b4", lw=1.8)  # closest reference
        ax_full.plot(wavelengths_nm, em * scale, "--", label=f"{method_name} EM#{m.endmember_idx + 1}", color="#d62728", lw=1.5)
        ax_full.set_title(
            f"EM#{m.endmember_idx + 1} → {m.label} ({m.mineral_group}) | "
            f"SAM={m.sam_deg:.2f}°, r={m.pearson_r:.3f}",
            fontsize=9.5,
        )
        ax_full.set_ylabel("Reflectance")
        if row == p - 1:
            ax_full.set_xlabel("Wavelength (nm)")
        ax_full.legend(fontsize=8, loc="lower right")
        ax_full.grid(True, alpha=0.25)

        ax_cr = axes[row, 1]
        if np.sum(swir_mask) >= 5:
            cr_ref = continuum_removal(wl_swir, ref[swir_mask])
            cr_em = continuum_removal(wl_swir, em[swir_mask])
            ax_cr.plot(wl_swir, cr_ref, label="USGS CR", color="#1f77b4", lw=1.8)
            ax_cr.plot(wl_swir, cr_em, "--", label=f"{method_name} CR", color="#d62728", lw=1.5)
            for b_center in ref_spec.diagnostic_bands_nm:
                if 1950.0 <= b_center <= 2480.0:
                    ax_cr.axvline(b_center, color="gray", linestyle=":", lw=0.9)
        ax_cr.set_title(f"SWIR Continuum-Removed (1950–2480 nm) | r_CR={m.cr_swir_r:.3f}", fontsize=9.5)
        ax_cr.set_ylabel("CR Reflectance")
        if row == p - 1:
            ax_cr.set_xlabel("Wavelength (nm)")
        ax_cr.legend(fontsize=8, loc="lower left")
        ax_cr.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_abundance_maps(
    abundances: np.ndarray,
    mineral_names: List[str],
    save_path: str | Path,
) -> None:
    p = abundances.shape[2]
    fig, axes = plt.subplots(1, p, figsize=(3.4 * p, 3.6), dpi=150)
    if p == 1:
        axes = [axes]
    for i in range(p):
        im = axes[i].imshow(abundances[:, :, i], cmap="inferno", vmin=0.0, vmax=1.0)
        axes[i].set_title(mineral_names[i], fontsize=10)
        axes[i].axis("off")
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    fig.suptitle("FCLS Linear Spectral Unmixing Abundance Maps", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_detection_maps(
    score_maps: Dict[str, np.ndarray],
    save_path: str | Path,
    ground_truth: Optional[np.ndarray] = None,
    title: str = "Detection Score Maps",
) -> None:
    n = len(score_maps)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.9), dpi=150)
    if n == 1:
        axes = [axes]
    for ax, (name, smap) in zip(axes, score_maps.items()):
        lo, hi = np.percentile(smap, [1.0, 99.8])
        im = ax.imshow(smap, cmap="turbo", vmin=lo, vmax=hi)
        if ground_truth is not None:
            ax.contour(ground_truth.astype(float), levels=[0.5], colors="white", linewidths=0.9)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    roc_results: Dict[str, ROCResult],
    title: str,
    save_path: str | Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]

    for (name, res), col in zip(roc_results.items(), colors):
        lbl = f"{name} (AUC = {res.auc:.4f})"
        axes[0].plot(res.fpr, res.tpr, lw=2.0, color=col, label=lbl)
        fpr_log = np.maximum(res.fpr, 1e-4)
        axes[1].semilogx(fpr_log, res.tpr, lw=2.0, color=col, label=lbl)

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    axes[0].set_title(f"{title} — Linear ROC")
    axes[0].set_xlabel("False Alarm Rate ($P_{{FA}}$)")
    axes[0].set_ylabel("Probability of Detection ($P_D$)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title(f"{title} — Log-$P_{{FA}}$ ROC (Low-FAR Regime)")
    axes[1].set_xlabel("False Alarm Rate ($P_{{FA}}$, log scale)")
    axes[1].set_ylabel("Probability of Detection ($P_D$)")
    axes[1].set_xlim(1e-4, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
