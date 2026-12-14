import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hsi_detection.detection import (
    ace_detector, cem_detector, global_rx, local_rx,
    rx_cfar_threshold, sam_detector, spectral_matched_filter,
)
from hsi_detection.io import generate_synthetic_cuprite_scene
from hsi_detection.validation import compute_roc


class TestDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = generate_synthetic_cuprite_scene(height=80, width=80, snr_db=35.0, seed=42)

    def test_target_detectors_high_auc(self):
        cube, d, gt = self.scene.cube.data, self.scene.target_spectrum, self.scene.target_mask
        for name, scores in [
            ("SMF", spectral_matched_filter(cube, d)),
            ("ACE", ace_detector(cube, d, signed=True)),
            ("CEM", cem_detector(cube, d)),
        ]:
            self.assertGreater(compute_roc(scores, gt).auc, 0.95, f"{name} AUC low")
        self.assertEqual(sam_detector(cube, d).shape, gt.shape)

    def test_ground_truth_consistency_and_variability(self):
        s = self.scene
        ok = ~s.outlier_mask
        np.testing.assert_allclose(s.all_abundances[ok].sum(axis=1), 1.0, atol=1e-9)
        self.assertEqual(s.all_abundances.shape[2], len(s.material_names))
        # Target pixels must not be exact copies of the library spectrum (no inverse crime):
        # on the full default scene (sub-pixel targets down to 3 %), SAM, which has no
        # background model, must fall clearly behind ACE. (On cropped scenes the SAM AUC
        # depends strongly on which background happens to surround the few targets.)
        full = generate_synthetic_cuprite_scene(seed=42)
        gt = full.target_mask
        sam_auc = compute_roc(sam_detector(full.cube.data, full.target_spectrum), gt).auc
        ace_auc = compute_roc(ace_detector(full.cube.data, full.target_spectrum), gt).auc
        self.assertGreater(ace_auc - sam_auc, 0.03)

    def test_ace_scale_invariance_cfar(self):
        cube, d = self.scene.cube.data, self.scene.target_spectrum
        np.testing.assert_allclose(
            ace_detector(cube, d, reg_alpha=1e-4, signed=True),
            ace_detector(cube * 2.5, d * 2.5, reg_alpha=1e-4, signed=True),
            atol=1e-6,
        )

    def test_global_and_local_rx(self):
        cube, gt = self.scene.cube.data, self.scene.anomaly_mask
        self.assertGreater(compute_roc(global_rx(cube, reg_alpha=1e-4), gt).auc, 0.95)
        self.assertGreater(compute_roc(local_rx(cube, 5, 13, 1e-2, 10), gt).auc, 0.90)
        self.assertGreater(rx_cfar_threshold(cube.shape[2], 0.01), rx_cfar_threshold(cube.shape[2], 0.05))


if __name__ == "__main__":
    unittest.main()
