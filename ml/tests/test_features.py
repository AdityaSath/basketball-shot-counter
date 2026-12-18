"""Tests for ml/features.py. Run from repo root: python3 -m unittest discover -s ml/tests"""

from pathlib import Path
import sys
import unittest

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

import numpy as np

import common
from common import METADATA_COLUMNS, PRE_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES
from features import FEATURE_CATALOG, FEATURE_NAMES, OUTPUT_FEATURE_NAMES, extract_features, window_features

T = (np.arange(WINDOW_SAMPLES) - PRE_SAMPLES) / SAMPLE_RATE   # seconds, peak at 0


def make_window(accel=None, gyro=None, arm=None) -> np.ndarray:
    """[3, 250] window; unspecified channels are a small constant."""
    flat = np.full(WINDOW_SAMPLES, 1.0)
    return np.stack([flat if s is None else np.asarray(s, dtype=float) for s in (accel, gyro, arm)])


def gaussian(amplitude=20.0, center=PRE_SAMPLES, sigma=8.0):
    i = np.arange(WINDOW_SAMPLES)
    return amplitude * np.exp(-0.5 * ((i - center) / sigma) ** 2)


class SyntheticWindowTests(unittest.TestCase):
    def test_constant_signal_is_finite_with_defined_values(self):
        f = window_features(make_window(np.full(WINDOW_SAMPLES, 5.0), np.zeros(WINDOW_SAMPLES),
                                        np.full(WINDOW_SAMPLES, 30.0)))
        self.assertTrue(all(np.isfinite(v) for v in f.values()))
        for p in ("accel", "gyro", "arm"):
            self.assertEqual(f[f"{p}_std"], 0.0)
            self.assertEqual(f[f"{p}_skew"], 0.0)
            self.assertEqual(f[f"{p}_kurtosis"], 0.0)
            self.assertEqual(f[f"{p}_spectral_entropy"], 0.0)
            self.assertEqual(f[f"{p}_dominant_freq"], 0.0)
            self.assertEqual(f[f"{p}_n_local_peaks"], 0.0)
        self.assertEqual(f["accel_mean"], 5.0)
        self.assertEqual(f["accel_energy"], 25.0)
        self.assertAlmostEqual(f["accel_area"], 5.0 * (WINDOW_SAMPLES - 1) / SAMPLE_RATE)
        self.assertEqual(f["corr_accel_gyro"], 0.0)
        self.assertEqual(f["corr_accel_arm"], 0.0)
        self.assertEqual(f["gyro_rise_time"], 0.0)   # max <= 0 -> rise/fall defined as 0
        self.assertEqual(f["accel_peak_prominence"], 0.0)
        self.assertEqual(f["accel_peak_width_s"], 0.0)

    def test_zero_accel_peak_gives_zero_ratio(self):
        f = window_features(make_window(np.zeros(WINDOW_SAMPLES), gaussian(5.0)))
        self.assertEqual(f["ratio_gyro_accel_peak"], 0.0)

    def test_sine_3hz_frequency_features(self):
        f = window_features(make_window(10 + np.sin(2 * np.pi * 3.0 * T)))
        # Bin spacing is 100/250 = 0.4 Hz, so 3 Hz falls between bins 2.8 and 3.2.
        self.assertAlmostEqual(f["accel_dominant_freq"], 3.0, delta=0.21)
        self.assertGreater(f["accel_band_2_5"], 0.9)
        self.assertGreater(f["accel_band_2_5"], f["accel_band_0_2"] + f["accel_band_5_10"])
        self.assertAlmostEqual(f["accel_spectral_centroid"], 3.0, delta=0.5)
        self.assertLess(f["accel_spectral_entropy"], 0.5)
        self.assertAlmostEqual(f["accel_mean"], 10.0, delta=0.05)

    def test_white_noise_has_high_entropy_and_fractions_in_range(self):
        rng = np.random.default_rng(0)
        f = window_features(make_window(rng.normal(size=WINDOW_SAMPLES)))
        self.assertGreater(f["accel_spectral_entropy"], 0.8)
        bands = [f[f"accel_{b}"] for b in ("band_0_2", "band_2_5", "band_5_10")]
        self.assertTrue(all(0 <= b <= 1 for b in bands))
        self.assertLessEqual(sum(bands), 1 + 1e-9)

    def test_gaussian_peak_at_center(self):
        f = window_features(make_window(gaussian(amplitude=20.0, sigma=8.0)))
        self.assertEqual(f["accel_time_to_max"], 0.0)
        self.assertAlmostEqual(f["accel_peak_height"], 20.0)
        self.assertAlmostEqual(f["accel_max"], 20.0)
        self.assertAlmostEqual(f["accel_peak_prominence"], 20.0, places=3)
        # Full width at half maximum of a Gaussian = 2.3548 * sigma samples.
        self.assertAlmostEqual(f["accel_peak_width_s"], 2.3548 * 8.0 / SAMPLE_RATE, delta=0.01)
        # Rise/fall: last/first sample below 10 (half of 20) is 10 samples from the center.
        half = int(np.floor(8.0 * np.sqrt(2 * np.log(2)))) + 1
        self.assertAlmostEqual(f["accel_rise_time"], half / SAMPLE_RATE)
        self.assertAlmostEqual(f["accel_fall_time"], half / SAMPLE_RATE)
        self.assertEqual(f["accel_n_local_peaks"], 1.0)
        self.assertAlmostEqual(f["accel_area"], 20.0 * 8.0 * np.sqrt(2 * np.pi) / SAMPLE_RATE, places=4)

    def test_time_to_max_off_center_and_two_peaks(self):
        x = gaussian(20.0, center=PRE_SAMPLES + 30) + gaussian(10.0, center=40)
        f = window_features(make_window(x))
        self.assertAlmostEqual(f["accel_time_to_max"], 0.30)
        self.assertEqual(f["accel_n_local_peaks"], 2.0)

    def test_phases(self):
        x = np.zeros(WINDOW_SAMPLES)
        x[:130], x[130:170], x[170:] = 1.0, 5.0, 2.0
        f = window_features(make_window(x))
        self.assertEqual((f["accel_pre_mean"], f["accel_release_mean"], f["accel_post_mean"]), (1.0, 5.0, 2.0))
        self.assertEqual(f["accel_release_max"], 5.0)
        self.assertEqual(f["accel_pre_std"], 0.0)

    def test_slopes(self):
        x = np.arange(WINDOW_SAMPLES) * 0.02          # 0.02 per sample = 2 per second
        f = window_features(make_window(x))
        self.assertAlmostEqual(f["accel_mean_abs_slope"], 2.0)
        self.assertAlmostEqual(f["accel_max_slope"], 2.0)

    def test_gyro_active_time_half_second(self):
        gyro = np.zeros(WINDOW_SAMPLES)
        gyro[120:170] = 5.0                           # 50 samples = 0.5 s above 3 rad/s
        gyro[10:40] = 9.0                             # before -1.0 s: must not count
        f = window_features(make_window(gaussian(), gyro))
        self.assertAlmostEqual(f["gyro_active_time_s"], 0.5)

    def test_arm_time_above_60(self):
        arm = np.full(WINDOW_SAMPLES, 20.0)
        arm[140:170] = 90.0                           # 30 samples = 0.3 s
        f = window_features(make_window(gaussian(), None, arm))
        self.assertAlmostEqual(f["arm_time_above_60_s"], 0.3)
        self.assertEqual(f["arm_at_release"], 90.0)
        self.assertEqual(f["arm_max"], 90.0)

    def test_lag_sign_and_ratio(self):
        accel = gaussian(20.0, center=PRE_SAMPLES)
        later = window_features(make_window(accel, gaussian(6.0, center=PRE_SAMPLES + 10)))
        earlier = window_features(make_window(accel, gaussian(6.0, center=PRE_SAMPLES - 5)))
        self.assertAlmostEqual(later["lag_accel_gyro_s"], 0.10)    # gyro peaks after accel
        self.assertAlmostEqual(earlier["lag_accel_gyro_s"], -0.05)  # gyro peaks before accel
        self.assertAlmostEqual(later["ratio_gyro_accel_peak"], 6.0 / 20.0)

    def test_correlation(self):
        accel = gaussian(20.0)
        f = window_features(make_window(accel, 2 * accel + 1, -accel))
        self.assertAlmostEqual(f["corr_accel_gyro"], 1.0)
        self.assertAlmostEqual(f["corr_accel_arm"], -1.0)

    def test_bad_shape_rejected(self):
        with self.assertRaises(ValueError):
            window_features(np.zeros((3, 100)))


class NamingTests(unittest.TestCase):
    EXCLUDED = ("peak_time", "start_s", "end_s", "shot_index", "recording", "detected_count",
                "player", "phone", "device", "window_id", "shot_type")

    def test_names_unique_and_prefixed(self):
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))
        for name in FEATURE_NAMES:
            self.assertRegex(name, r"^(accel|gyro|arm|corr|lag|ratio)_[a-z0-9_]+$")
        per_signal = [f for f in FEATURE_CATALOG if f["signal"] != "cross"]
        for f in per_signal:
            self.assertTrue(f["name"].startswith(f["signal"] + "_"), f["name"])
        for f in FEATURE_CATALOG:
            if f["signal"] == "cross":
                self.assertEqual(f["group"], "cross_signal")

    def test_no_excluded_or_metadata_columns(self):
        for name in FEATURE_NAMES:
            self.assertNotIn(name, METADATA_COLUMNS)
            for bad in self.EXCLUDED:
                self.assertNotIn(bad, name)
        self.assertNotIn("peak_height", FEATURE_NAMES)   # windows.csv column, never a feature

    def test_catalog_has_definitions_and_units(self):
        for f in FEATURE_CATALOG:
            self.assertTrue(f["definition"] and f["units"] and f["group"], f["name"])

    def test_extractor_matches_catalog(self):
        f = window_features(make_window(gaussian()))
        self.assertEqual(list(f), FEATURE_NAMES)


@unittest.skipUnless(common.WINDOWS_CSV.exists() and common.WINDOWS_NPZ.exists(),
                     "ml/data/windows.* not generated (run python3 ml/segment_windows.py)")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index, cls.signals = common.load_windows()
        cls.table = extract_features(cls.index, cls.signals)

    def test_all_features_finite(self):
        self.assertTrue(np.isfinite(self.table[OUTPUT_FEATURE_NAMES].to_numpy(dtype=float)).all())

    def test_columns_and_row_order(self):
        self.assertEqual(list(self.table.columns), METADATA_COLUMNS + OUTPUT_FEATURE_NAMES)
        self.assertEqual(self.table.window_id.tolist(), self.index.window_id.tolist())
        self.assertEqual(len(self.table), 125)

    def test_peak_height_matches_windows_csv(self):
        # windows.csv stores peak_height rounded to 4 decimals -> agreement within 5e-5.
        np.testing.assert_allclose(self.table.accel_peak_height, self.index.peak_height, atol=5e-5, rtol=0)
        np.testing.assert_array_equal(self.table.accel_peak_height, self.signals[:, 0, PRE_SAMPLES])

    def test_saved_file_matches_and_load_features_strips_metadata(self):
        if not common.FEATURES_CSV.exists():
            self.skipTest("ml/data/features.csv not generated yet")
        X, y, groups, meta = common.load_features()
        self.assertEqual(list(X.columns), OUTPUT_FEATURE_NAMES)
        self.assertNotIn("accel_time_to_max", X.columns)
        self.assertFalse(set(METADATA_COLUMNS) & set(X.columns))
        self.assertEqual(meta.window_id.tolist(), self.index.window_id.tolist())
        self.assertEqual(y.tolist(), self.index.shot_type.tolist())
        self.assertEqual(groups.tolist(), self.index.player.tolist())
        np.testing.assert_allclose(X.to_numpy(), self.table[OUTPUT_FEATURE_NAMES].to_numpy(), rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
