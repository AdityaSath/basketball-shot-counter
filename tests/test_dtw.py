"""DTW distance and shot-shape templates."""

import unittest

import numpy as np

from basketball_shots.dtw import build_template, dtw_distance, shot_window


def bump(n=76, center=38, width=4.0):
    x = np.arange(n)
    return np.exp(-0.5 * ((x - center) / width) ** 2)


class DTWTests(unittest.TestCase):
    def test_identical_curves_have_zero_distance(self):
        self.assertAlmostEqual(dtw_distance(bump(), bump()), 0.0)

    def test_time_shift_costs_less_than_shape_change(self):
        shifted = dtw_distance(bump(), bump(center=42))
        different = dtw_distance(bump(), np.full(76, 0.5))
        self.assertLess(shifted, 0.05)
        self.assertGreater(different, shifted * 3)

    def test_window_is_peak_normalized_and_fixed_length(self):
        values = np.zeros(1000)
        values[[10, 500]] = 40.0
        window = shot_window(values, 500)
        self.assertAlmostEqual(window.max(), 1.0)
        self.assertEqual(len(window), len(shot_window(values, 10)))  # padded at edges

    def test_template_is_mean_and_rejects_empty(self):
        np.testing.assert_allclose(build_template([np.zeros(5), np.ones(5)]), 0.5)
        with self.assertRaises(ValueError):
            build_template([])


if __name__ == "__main__":
    unittest.main()
