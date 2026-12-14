"""Synthetic AVIRIS Cuprite-like hyperspectral scene generator with ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .loaders import HyperspectralCube, aviris_cuprite_188_wavelengths
from .usgs_library import SpectralLibrary, build_cuprite_reference_library


@dataclass
class SyntheticScene:
    """Synthetic scene with ground truth.

    ``true_endmembers`` / ``true_abundances`` cover only the background minerals
    (background abundances are scaled by ``1 - alpha`` wherever a target or
    anomaly was mixed in). ``all_endmembers`` / ``all_abundances`` additionally
    include the target and anomaly minerals, so they sum to one in every pixel
    except the artificial narrow-band outlier pixels (``outlier_mask``), which
    are not a mixture of any library mineral.
    """

    cube: HyperspectralCube
    library: SpectralLibrary
    background_minerals: List[str]
    true_endmembers: np.ndarray
    true_abundances: np.ndarray
    material_names: List[str]
    all_endmembers: np.ndarray
    all_abundances: np.ndarray
    outlier_mask: np.ndarray
    target_mineral: str
    target_spectrum: np.ndarray
    target_mask: np.ndarray
    target_abundance: np.ndarray
    anomaly_mineral: str
    anomaly_mask: np.ndarray
    illumination_map: np.ndarray


def _perturb_spectrum(
    spectrum: np.ndarray,
    wavelengths: np.ndarray,
    rng: np.random.Generator,
    amplitude: float,
    shift_std_nm: float,
) -> np.ndarray:
    """Intra-class spectral variability: band-centre shift + smooth gain distortion."""
    out = spectrum
    if shift_std_nm > 0:
        out = np.interp(wavelengths, wavelengths + rng.normal(0.0, shift_std_nm), spectrum)
    if amplitude > 0:
        smooth = gaussian_filter1d(rng.standard_normal(wavelengths.size), sigma=12.0, mode="nearest")
        smooth /= np.std(smooth) + 1e-12
        out = out * (1.0 + amplitude * smooth)
    return np.clip(out, 0.01, 1.0)


def generate_synthetic_cuprite_scene(
    height: int = 120,
    width: int = 120,
    snr_db: float = 35.0,
    target_mineral: str = "Buddingtonite",
    anomaly_mineral: str = "Jarosite",
    seed: int = 42,
    target_variability: float = 0.03,
    target_shift_nm: float = 4.0,
    target_sites: Optional[List[Tuple[int, int, int, float]]] = None,
) -> SyntheticScene:
    """Generate a realistic Cuprite-like 188-band AVIRIS cube with ground truth.

    To avoid the "inverse crime" (detecting exactly the spectrum that was
    planted), every target pixel receives its own perturbed copy of the library
    spectrum: a random band-centre shift (std ``target_shift_nm``) and a smooth
    multiplicative amplitude distortion (std ``target_variability``). Detectors
    are still given the undistorted library spectrum (``target_spectrum``).

    ``target_sites`` is a list of ``(row, col, radius, abundance)`` tuples.
    """
    rng = np.random.default_rng(seed)
    wavelengths = aviris_cuprite_188_wavelengths()
    library = build_cuprite_reference_library(wavelengths)

    bg_minerals = ["Alunite", "Kaolinite", "Calcite", "Muscovite", "Chalcedony"]
    _, endmembers = library.resampled_matrix(wavelengths, bg_minerals)
    num_em = endmembers.shape[0]

    fields = np.zeros((height, width, num_em), dtype=np.float64)
    for k in range(num_em):
        raw = rng.standard_normal((height, width))
        fields[:, :, k] = gaussian_filter(raw, sigma=11.0 + 2.0 * k)

    fields = (fields - fields.mean(axis=(0, 1), keepdims=True)) / (
        fields.std(axis=(0, 1), keepdims=True) + 1e-8
    )
    exp_f = np.exp(2.2 * fields)
    abundances = exp_f / np.sum(exp_f, axis=2, keepdims=True)

    pure_centers = [
        (18, 20),
        (22, width - 25),
        (height - 22, 24),
        (height - 20, width - 22),
        (height // 2, width // 2),
    ]
    yy, xx = np.ogrid[:height, :width]
    for k, (cy, cx) in enumerate(pure_centers):
        patch = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 25
        abundances[patch, :] = 0.0
        abundances[patch, k] = 1.0

    abundances = np.clip(abundances, 0.0, 1.0)
    abundances /= np.sum(abundances, axis=2, keepdims=True)

    clean_cube = np.tensordot(abundances, endmembers, axes=([2], [0]))

    bg_abundances = abundances.copy()
    target_spec = library.get(target_mineral).reflectance.copy()
    target_mask = np.zeros((height, width), dtype=bool)
    target_abundance = np.zeros((height, width), dtype=np.float64)
    if target_sites is None:
        target_sites = [
            (35, 45, 3, 0.90),
            (40, 82, 3, 0.60),
            (80, 42, 3, 0.35),
            (85, 80, 2, 0.25),
            (62, 36, 2, 0.15),
            (100, 88, 2, 0.10),
            (100, 40, 2, 0.05),
            (20, 40, 2, 0.03),
        ]
    for cy, cx, rad, alpha in target_sites:
        if cy < height and cx < width:
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2
            target_mask |= mask
            target_abundance[mask] = alpha
            variants = np.stack([
                _perturb_spectrum(target_spec, wavelengths, rng, target_variability, target_shift_nm)
                for _ in range(int(mask.sum()))
            ])
            clean_cube[mask] = alpha * variants + (1.0 - alpha) * clean_cube[mask]
            bg_abundances[mask] *= 1.0 - alpha

    anomaly_spec = library.get(anomaly_mineral).reflectance.copy()
    anomaly_mask = np.zeros((height, width), dtype=bool)
    anomaly_abundance = np.zeros((height, width), dtype=np.float64)
    for cy, cx, rad, alpha in [
        (15, 62, 1, 0.95),
        (60, 18, 1, 0.85),
        (102, 58, 1, 0.80),
        (62, 102, 1, 0.70),
    ]:
        if cy < height and cx < width:
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2
            anomaly_mask |= mask
            clean_cube[mask] = alpha * anomaly_spec + (1.0 - alpha) * clean_cube[mask]
            bg_abundances[mask] *= 1.0 - alpha
            target_abundance[mask] *= 1.0 - alpha
            anomaly_abundance[mask] = alpha

    outlier_mask = np.zeros((height, width), dtype=bool)
    if height > 75 and width > 75:
        outlier_spec = np.clip(0.45 + 0.15 * np.sin(wavelengths / 180.0), 0.05, 0.95)
        outlier_mask[56:58, 72:74] = True
        anomaly_mask |= outlier_mask
        clean_cube[outlier_mask] = outlier_spec
        bg_abundances[outlier_mask] = 0.0
        target_abundance[outlier_mask] = 0.0
        anomaly_abundance[outlier_mask] = 0.0

    all_names = bg_minerals + [target_mineral, anomaly_mineral]
    all_endmembers = np.vstack([endmembers, target_spec[np.newaxis, :], anomaly_spec[np.newaxis, :]])
    all_abundances = np.concatenate(
        [bg_abundances, target_abundance[:, :, np.newaxis], anomaly_abundance[:, :, np.newaxis]], axis=2
    )

    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
    illumination = 1.0 + 0.08 * np.sin(2.5 * gx + 1.5 * gy)
    shaded_cube = clean_cube * illumination[:, :, np.newaxis]

    signal_power = float(np.mean(shaded_cube ** 2))
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    band_noise_profile = 1.0 + 0.35 * ((wavelengths - wavelengths.min()) / (wavelengths.max() - wavelengths.min())) ** 2
    band_noise_profile /= np.sqrt(np.mean(band_noise_profile ** 2))
    noise_std = np.sqrt(noise_power) * band_noise_profile[np.newaxis, np.newaxis, :]
    noisy_cube = np.clip(shaded_cube + rng.normal(0.0, noise_std, size=shaded_cube.shape), 0.0, 1.2)

    cube = HyperspectralCube(
        data=noisy_cube,
        wavelengths_nm=wavelengths,
        sensor="AVIRIS Cuprite (Synthetic Benchmark)",
        metadata={"snr_db": snr_db, "target_mineral": target_mineral, "anomaly_mineral": anomaly_mineral, "seed": seed},
    )

    return SyntheticScene(
        cube=cube,
        library=library,
        background_minerals=bg_minerals,
        true_endmembers=endmembers,
        true_abundances=bg_abundances,
        material_names=all_names,
        all_endmembers=all_endmembers,
        all_abundances=all_abundances,
        outlier_mask=outlier_mask,
        target_mineral=target_mineral,
        target_spectrum=target_spec,
        target_mask=target_mask,
        target_abundance=target_abundance,
        anomaly_mineral=anomaly_mineral,
        anomaly_mask=anomaly_mask,
        illumination_map=illumination,
    )
