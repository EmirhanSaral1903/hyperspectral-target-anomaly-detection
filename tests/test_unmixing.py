import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hsi_detection.io import generate_synthetic_cuprite_scene
from hsi_detection.unmixing import fcls, ncls, nfindr, ucls, vca
from hsi_detection.validation import match_endmembers_to_library


class TestUnmixing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = generate_synthetic_cuprite_scene(height=50, width=50, snr_db=40.0, seed=11)

    def test_vca_and_nfindr_recover_minerals(self):
        cube, wl = self.scene.cube.data, self.scene.cube.wavelengths_nm
        vca_res = vca(cube, num_endmembers=5, seed=11)
        nf_res = nfindr(cube, num_endmembers=5, seed=11)
        vca_m = match_endmembers_to_library(vca_res.endmembers, wl, self.scene.library)
        nf_m = match_endmembers_to_library(nf_res.endmembers, wl, self.scene.library)
        self.assertLess(np.mean([m.sam_deg for m in vca_m]), 8.0)
        self.assertLess(np.mean([m.sam_deg for m in nf_m]), 8.0)

    def test_fcls_constraints_and_accuracy(self):
        em = self.scene.true_endmembers
        a_true = np.random.default_rng(0).dirichlet(np.ones(em.shape[0]), size=50)
        x = a_true @ em
        a_ucls = ucls(x, em)
        a_ncls = ncls(x, em)
        a_fcls, rmse = fcls(x, em, max_iter=500, tol=1e-7)
        self.assertEqual(a_ucls.shape, a_true.shape)
        self.assertTrue(np.all(a_ncls >= -1e-9))
        self.assertTrue(np.all(a_fcls >= -1e-9))
        np.testing.assert_allclose(np.sum(a_fcls, axis=1), 1.0, atol=1e-5)
        self.assertLess(rmse, 1e-4)
        self.assertLess(float(np.sqrt(np.mean((a_fcls - a_true) ** 2))), 1e-3)


if __name__ == "__main__":
    unittest.main()
