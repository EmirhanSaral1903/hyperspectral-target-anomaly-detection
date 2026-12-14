import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hsi_detection.io import generate_synthetic_cuprite_scene
from hsi_detection.preprocessing import MNFTransform, PCATransform, band_depth, continuum_removal


class TestDimensionalityAndContinuum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = generate_synthetic_cuprite_scene(height=40, width=40, snr_db=30.0, seed=7)

    def test_pca_shapes_orthonormality_and_reconstruction(self):
        cube = self.scene.cube.data
        pca = PCATransform(n_components=10).fit(cube)
        scores = pca.transform(cube)
        self.assertEqual(scores.shape, (40, 40, 10))
        np.testing.assert_allclose(pca.components_.T @ pca.components_, np.eye(10), atol=1e-10)
        self.assertGreater(float(np.sum(pca.explained_variance_ratio_[:10])), 0.75)

        pca_full = PCATransform(n_components=None).fit(cube)
        rec_full = pca_full.inverse_transform(pca_full.transform(cube))
        np.testing.assert_allclose(rec_full, cube, atol=1e-10)

    def test_mnf_ordering_and_denoising(self):
        cube = self.scene.cube.data
        mnf = MNFTransform(n_components=10).fit(cube)
        self.assertTrue(np.all(np.diff(mnf.eigenvalues_) <= 1e-10))
        self.assertGreater(float(mnf.snr_estimate_[0]), 5.0)
        denoised = mnf.inverse_transform(mnf.transform(cube))
        self.assertEqual(denoised.shape, cube.shape)
        self.assertTrue(np.all(np.isfinite(denoised)))

    def test_continuum_removal_bounds_and_band_depth(self):
        wl = self.scene.cube.wavelengths_nm
        kaolinite = self.scene.library.get("Kaolinite").reflectance
        cr = continuum_removal(wl, kaolinite)
        self.assertTrue(np.all(cr >= 0.0) and np.all(cr <= 1.0 + 1e-9))
        self.assertGreater(band_depth(wl, kaolinite, center_nm=2206.0, window_nm=20.0), 0.25)


if __name__ == "__main__":
    unittest.main()
