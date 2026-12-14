#!/usr/bin/env python3
"""End-to-end Hyperspectral Target & Anomaly Detection Pipeline (AVIRIS / EnMAP / Synthetic)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hsi_detection.io import (
    build_cuprite_reference_library,
    generate_synthetic_cuprite_scene,
    load_enmap_geotiff,
    load_envi,
    load_mat_cuprite,
    remove_bad_bands,
)
from hsi_detection.preprocessing import MNFTransform, PCATransform
from hsi_detection.unmixing import fcls, nfindr, vca
from hsi_detection.detection import (
    ace_detector,
    cem_detector,
    global_rx,
    local_rx,
    rx_cfar_threshold,
    sam_detector,
    spectral_matched_filter,
)
from hsi_detection.validation import (
    compute_roc,
    match_abundance_maps,
    match_endmembers_to_library,
)
from hsi_detection.visualization import (
    plot_abundance_maps,
    plot_detection_maps,
    plot_endmembers_vs_usgs,
    plot_pca_mnf_comparison,
    plot_roc_curves,
    plot_scene_overview,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hyperspectral Unmixing, Target Detection (SMF/ACE/CEM), and Anomaly Detection (RX)."
    )
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "default_config.json"))
    parser.add_argument("--mode", choices=["synthetic", "aviris", "enmap"], default=None)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--target-mineral", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--skip-local-rx", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    mode = args.mode or cfg.get("mode", "synthetic")
    out_dir = Path(args.output_dir or cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))

    target_mask = None
    anomaly_mask = None
    true_abundances = None
    abundance_eval_mask = None

    if mode == "synthetic":
        syn_cfg = cfg["synthetic"]
        target_mineral = args.target_mineral or syn_cfg["target_mineral"]
        scene = generate_synthetic_cuprite_scene(
            height=int(syn_cfg["height"]),
            width=int(syn_cfg["width"]),
            snr_db=float(syn_cfg["snr_db"]),
            target_mineral=target_mineral,
            anomaly_mineral=syn_cfg["anomaly_mineral"],
            seed=seed,
            target_variability=float(syn_cfg.get("target_variability", 0.03)),
            target_shift_nm=float(syn_cfg.get("target_shift_nm", 4.0)),
        )
        cube, library = scene.cube, scene.library
        target_spectrum = scene.target_spectrum
        target_mask, anomaly_mask = scene.target_mask, scene.anomaly_mask
        # Full ground truth (background + target + anomaly minerals); the artificial
        # narrow-band outlier pixels are no library mixture and are excluded.
        true_abundances = scene.all_abundances
        abundance_eval_mask = ~scene.outlier_mask
    elif mode == "aviris":
        if not args.input:
            raise ValueError("--input path is required for --mode aviris (.mat or .hdr)")
        inp = Path(args.input)
        cube = load_mat_cuprite(inp) if inp.suffix.lower() == ".mat" else load_envi(inp)
        if cfg["preprocessing"].get("remove_water_vapor_bands", True) and cube.num_bands > 195:
            cube = remove_bad_bands(cube)
        library = build_cuprite_reference_library(cube.wavelengths_nm)
        target_mineral = args.target_mineral or "Buddingtonite"
        target_spectrum = library.get(target_mineral).reflectance
    elif mode == "enmap":
        if not args.input:
            raise ValueError("--input path is required for --mode enmap (.tif)")
        cube = load_enmap_geotiff(args.input)
        if cfg["preprocessing"].get("remove_water_vapor_bands", True):
            cube = remove_bad_bands(cube)
        library = build_cuprite_reference_library(cube.wavelengths_nm)
        target_mineral = args.target_mineral or "Alunite"
        target_spectrum = library.get(target_mineral).reflectance
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    print(f"[INFO] Loaded cube: sensor='{cube.sensor}', shape={cube.shape}, "
          f"wavelengths=[{cube.wavelengths_nm[0]:.1f}, {cube.wavelengths_nm[-1]:.1f}] nm")

    plot_scene_overview(cube.data, cube.wavelengths_nm, out_dir / "01_scene_overview.png",
                        target_mask=target_mask, anomaly_mask=anomaly_mask)

    k_pca = int(cfg["preprocessing"]["pca_components"])
    k_mnf = int(cfg["preprocessing"]["mnf_components"])
    pca = PCATransform(n_components=k_pca).fit(cube.data)
    pca_scores = pca.transform(cube.data)
    mnf = MNFTransform(n_components=k_mnf).fit(cube.data)
    mnf_scores = mnf.transform(cube.data)
    denoised_cube = mnf.inverse_transform(mnf_scores)

    plot_pca_mnf_comparison(pca, mnf, pca_scores, mnf_scores, out_dir / "02_pca_mnf_analysis.png")
    print(f"[INFO] PCA top-{k_pca} cumulative variance: {np.sum(pca.explained_variance_ratio_[:k_pca])*100:.2f}%")
    print(f"[INFO] MNF top-5 estimated SNR: {np.round(mnf.snr_estimate_[:5], 2).tolist()}")

    unmix_input = denoised_cube if cfg["preprocessing"].get("denoise_with_mnf", True) else cube.data

    num_em = int(cfg["unmixing"]["num_endmembers"])
    vca_res = vca(unmix_input, num_endmembers=num_em, seed=seed)
    nfindr_res = nfindr(unmix_input, num_endmembers=num_em, seed=seed)
    vca_matches = match_endmembers_to_library(vca_res.endmembers, cube.wavelengths_nm, library)
    nfindr_matches = match_endmembers_to_library(nfindr_res.endmembers, cube.wavelengths_nm, library)

    vca_mean_sam = float(np.mean([m.sam_deg for m in vca_matches]))
    nfindr_mean_sam = float(np.mean([m.sam_deg for m in nfindr_matches]))
    print(f"[INFO] VCA USGS validation mean SAM:     {vca_mean_sam:.2f} deg ({[m.label for m in vca_matches]})")
    print(f"[INFO] N-FINDR USGS validation mean SAM: {nfindr_mean_sam:.2f} deg ({[m.label for m in nfindr_matches]})")

    plot_endmembers_vs_usgs(cube.wavelengths_nm, vca_res.endmembers, vca_matches, library,
                            "VCA", out_dir / "03_endmembers_vca_vs_usgs.png")
    plot_endmembers_vs_usgs(cube.wavelengths_nm, nfindr_res.endmembers, nfindr_matches, library,
                            "N-FINDR", out_dir / "04_endmembers_nfindr_vs_usgs.png")

    best_em_res, best_matches = (nfindr_res, nfindr_matches) if nfindr_mean_sam <= vca_mean_sam else (vca_res, vca_matches)

    abundances, fcls_rec_rmse = fcls(
        unmix_input,
        best_em_res.endmembers,
        max_iter=int(cfg["unmixing"]["fcls_max_iter"]),
        tol=float(cfg["unmixing"]["fcls_tol"]),
    )
    plot_abundance_maps(abundances, [m.label for m in best_matches], out_dir / "05_fcls_abundances.png")

    abund_gt_rmse = None
    if true_abundances is not None and abundances.shape[:2] == true_abundances.shape[:2]:
        eval_mask = abundance_eval_mask if abundance_eval_mask is not None else np.ones(abundances.shape[:2], bool)
        _, abund_gt_rmse = match_abundance_maps(
            abundances[eval_mask][np.newaxis], true_abundances[eval_mask][np.newaxis]
        )
        print(f"[INFO] FCLS Reconstruction RMSE: {fcls_rec_rmse:.5f} | Ground-Truth Abundance RMSE: {abund_gt_rmse:.4f}")
    else:
        print(f"[INFO] FCLS Reconstruction RMSE: {fcls_rec_rmse:.5f}")

    reg_alpha = float(cfg["detection"]["reg_alpha"])
    target_scores = {
        "SMF (AMF)": spectral_matched_filter(cube.data, target_spectrum, reg_alpha=reg_alpha),
        "ACE (ASD/CFAR)": ace_detector(cube.data, target_spectrum, reg_alpha=reg_alpha, signed=True),
        "CEM (MVDR)": cem_detector(cube.data, target_spectrum, reg_alpha=reg_alpha),
        "SAM (Cosine)": sam_detector(cube.data, target_spectrum, return_similarity=True),
    }
    plot_detection_maps(target_scores, out_dir / "06_target_detection_maps.png",
                        ground_truth=target_mask, title=f"Target Detection Maps — Target: {target_mineral}")

    anomaly_scores = {"Global RX": global_rx(cube.data, reg_alpha=reg_alpha)}
    if not args.skip_local_rx:
        anomaly_scores["Local RX (CA-CFAR)"] = local_rx(
            cube.data,
            inner_window=int(cfg["detection"]["local_rx_inner_window"]),
            outer_window=int(cfg["detection"]["local_rx_outer_window"]),
            reg_alpha=float(cfg["detection"]["local_rx_reg_alpha"]),
            pca_components=int(cfg["detection"]["local_rx_pca_components"]),
        )
    plot_detection_maps(anomaly_scores, out_dir / "07_anomaly_detection_maps.png",
                        ground_truth=anomaly_mask, title="Anomaly Detection Maps — Global RX vs Local RX")

    pfa_list = [float(p) for p in cfg["detection"]["cfar_pfa"]]
    report = {
        "mode": mode,
        "sensor": cube.sensor,
        "cube_shape": list(cube.shape),
        "target_mineral": target_mineral,
        "preprocessing": {
            "pca_cum_var": float(np.sum(pca.explained_variance_ratio_[:k_pca])),
            "mnf_top5_snr": [float(v) for v in mnf.snr_estimate_[:5]],
        },
        "endmember_validation": {
            "vca_mean_sam_deg": vca_mean_sam,
            "nfindr_mean_sam_deg": nfindr_mean_sam,
            "selected_method": best_em_res.method,
            "matches": [
                {
                    "endmember_idx": m.endmember_idx,
                    "mineral": m.matched_mineral,
                    "confident_match": m.confident,
                    "group": m.mineral_group,
                    "sam_deg": round(m.sam_deg, 3),
                    "pearson_r": round(m.pearson_r, 4),
                    "sid": round(m.sid, 6),
                    "cr_swir_r": round(m.cr_swir_r, 4),
                }
                for m in best_matches
            ],
        },
        "unmixing": {
            "fcls_reconstruction_rmse": fcls_rec_rmse,
            "ground_truth_abundance_rmse": abund_gt_rmse,
        },
        "cfar_rx_theoretical_thresholds": {
            f"pfa_{pfa}": round(rx_cfar_threshold(cube.num_bands, pfa), 2)
            for pfa in pfa_list
        },
    }
    if "Local RX (CA-CFAR)" in anomaly_scores:
        k_loc = min(int(cfg["detection"]["local_rx_pca_components"]), cube.num_bands)
        report["cfar_local_rx_theoretical_thresholds"] = {
            "dof": k_loc,
            **{f"pfa_{pfa}": round(rx_cfar_threshold(k_loc, pfa), 2) for pfa in pfa_list},
        }

    if target_mask is not None:
        target_rocs = {name: compute_roc(smap, target_mask, pfa_targets=pfa_list) for name, smap in target_scores.items()}
        plot_roc_curves(target_rocs, f"Target Detection ({target_mineral})", out_dir / "08_target_roc_curves.png")
        report["target_detection_metrics"] = {
            name: {"auc": round(res.auc, 5), "pd_at_pfa": {str(k): round(v, 4) for k, v in res.pd_at_pfa.items()}}
            for name, res in target_rocs.items()
        }
        print("\n--- Target Detection Performance ---")
        for name, res in target_rocs.items():
            print(f"  {name:16s} | AUC = {res.auc:.4f} | P_D @ P_FA=1% = {res.pd_at_pfa.get(0.01, 0.0):.4f}")

    if anomaly_mask is not None:
        anom_rocs = {name: compute_roc(smap, anomaly_mask, pfa_targets=pfa_list) for name, smap in anomaly_scores.items()}
        plot_roc_curves(anom_rocs, "Anomaly Detection (RX)", out_dir / "09_anomaly_roc_curves.png")
        report["anomaly_detection_metrics"] = {
            name: {"auc": round(res.auc, 5), "pd_at_pfa": {str(k): round(v, 4) for k, v in res.pd_at_pfa.items()}}
            for name, res in anom_rocs.items()
        }
        print("\n--- Anomaly Detection Performance ---")
        for name, res in anom_rocs.items():
            print(f"  {name:18s} | AUC = {res.auc:.4f} | P_D @ P_FA=1% = {res.pd_at_pfa.get(0.01, 0.0):.4f}")

    (out_dir / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Pipeline complete. Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
