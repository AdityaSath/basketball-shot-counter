"""Alternative smoothers: median, moving average, EMA."""

import unittest

import numpy as np

from basketball_shots.preprocessing import ema_smooth, median_smooth, moving_average


class SmoothingTests(unittest.TestCase):
    def test_constant_signals_are_unchanged(self):
        values = np.full(500, 3.0)
        for smoothed in (median_smooth(values, 15), moving_average(values, 9), ema_smooth(values, 0.3)):
            np.testing.assert_allclose(smoothed, 3.0)

    def test_median_removes_single_sample_spike(self):
        values = np.zeros(200)
        values[100] = 50.0
        self.assertEqual(median_smooth(values, 5).max(), 0.0)

    def test_moving_average_reduces_noise(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=5000)
        self.assertLess(moving_average(noise, 9).std(), noise.std() / 2)

    def test_ema_is_causal(self):
        values = np.zeros(300)
        values[200:] = 1.0
        smoothed = ema_smooth(values, 0.3)
        self.assertEqual(smoothed[:200].max(), 0.0)  # nothing before the step
        self.assertGreater(smoothed[210], 0.9)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            median_smooth(np.zeros(10), 4)
        with self.assertRaises(ValueError):
            moving_average(np.zeros(10), 0)
        with self.assertRaises(ValueError):
            ema_smooth(np.zeros(10), 0)


if __name__ == "__main__":
    unittest.main()
