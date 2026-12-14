import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hsi_detection.io import (
    aviris_cuprite_188_wavelengths, build_cuprite_reference_library,
    load_envi, load_usgs_splib07_ascii,
)
from hsi_detection.validation import (
    continuum_removed_swir_correlation, match_abundance_maps, match_endmembers_to_library,
    pearson_correlation, spectral_angle_deg, spectral_information_divergence,
)


class TestValidationAndIO(unittest.TestCase):
    def test_spectral_metrics_identity(self):
        wl = aviris_cuprite_188_wavelengths()
        lib = build_cuprite_reference_library(wl)
        alunite = lib.get("Alunite").reflectance
        kaolinite = lib.get("Kaolinite").reflectance
        self.assertAlmostEqual(spectral_angle_deg(alunite, alunite), 0.0, places=5)
        self.assertAlmostEqual(pearson_correlation(alunite, alunite), 1.0, places=6)
        self.assertAlmostEqual(spectral_information_divergence(alunite, alunite), 0.0, places=6)
        self.assertAlmostEqual(continuum_removed_swir_correlation(wl, alunite, alunite), 1.0, places=5)
        self.assertGreater(spectral_angle_deg(alunite, kaolinite), 2.0)

    def test_unmatched_flag_and_rectangular_abundance_matching(self):
        wl = aviris_cuprite_188_wavelengths()
        lib = build_cuprite_reference_library(wl)
        outlier = np.clip(0.45 + 0.15 * np.sin(wl / 180.0), 0.05, 0.95)
        ems = np.vstack([lib.get("Alunite").reflectance, outlier])
        matches = match_endmembers_to_library(ems, wl, lib)
        self.assertTrue(matches[0].confident)
        self.assertEqual(matches[0].label, "Alunite")
        self.assertFalse(matches[1].confident)
        self.assertTrue(matches[1].label.startswith("Unmatched"))

        rng = np.random.default_rng(0)
        true = rng.dirichlet(np.ones(3), size=(6, 5))
        est = np.concatenate([true[:, :, [2, 0, 1]], np.zeros((6, 5, 1))], axis=2)  # permuted + surplus channel
        col_ind, rmse = match_abundance_maps(est, true)
        np.testing.assert_array_equal(col_ind, [1, 2, 0])
        self.assertAlmostEqual(rmse, 0.0, places=12)

    def test_envi_roundtrip_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arr = np.random.default_rng(0).uniform(0.1, 0.8, size=(10, 12, 5)).astype(np.float32)
            img_path, hdr_path = tdir / "sample.bip", tdir / "sample.hdr"
            arr.tofile(img_path)
            hdr_path.write_text(
                "ENVI\nsamples = 12\nlines = 10\nbands = 5\nheader offset = 0\n"
                "data type = 4\ninterleave = bip\nbyte order = 0\n"
                "wavelength units = Micrometers\nwavelength = {0.5, 1.0, 1.5, 2.0, 2.4}\n",
                encoding="utf-8",
            )
            cube = load_envi(hdr_path, img_path)
            self.assertEqual(cube.shape, (10, 12, 5))
            np.testing.assert_allclose(cube.wavelengths_nm, [500, 1000, 1500, 2000, 2400])
            np.testing.assert_allclose(cube.data, arr, atol=1e-6)

    def test_usgs_splib07_ascii_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            wl_txt, rf_txt = tdir / "wl.txt", tdir / "alunite.txt"
            wl_txt.write_text("Wavelengths (um)\n0.5\n1.0\n1.4\n2.17\n", encoding="utf-8")
            rf_txt.write_text("Alunite Reflectance\n0.45\n0.70\n-1.23e34\n0.35\n", encoding="utf-8")
            spec = load_usgs_splib07_ascii(rf_txt, wl_txt, mineral_name="Alunite_Test")
            self.assertEqual(spec.wavelengths_nm.size, 3)
            np.testing.assert_allclose(spec.wavelengths_nm, [500.0, 1000.0, 2170.0])


if __name__ == "__main__":
    unittest.main()
