"""Arm angle from gravity: independent of strap orientation, 0 at the usual position."""

import unittest

import numpy as np
import pandas as pd

from basketball_shots.counting import PeakReading, confirm_arm_raise
from basketball_shots.io import SensorStream
from basketball_shots.orientation import ARM_ANGLE_COLUMN, arm_angle_deg


def gravity_stream(angles_deg, rest_axis=np.array([0.0, -1.0, 0.0])):
    """Gravity that tilts away from rest_axis by angles_deg (rotation about x)."""
    theta = np.radians(angles_deg)
    rotate = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    axes = 9.81 * np.array([rotate(t) @ rest_axis for t in theta])
    time = np.arange(len(theta)) / 100
    return SensorStream(time, axes, {}), time


class OrientationTests(unittest.TestCase):
    def test_angle_is_zero_at_rest_and_matches_raise(self):
        profile = np.r_[np.zeros(300), np.linspace(0, 120, 50), np.full(50, 120.0), np.zeros(300)]
        stream, time = gravity_stream(profile)
        angle = arm_angle_deg(stream, time)
        self.assertLess(angle[:300].max(), 1e-6)
        np.testing.assert_allclose(angle[350:400], 120.0, atol=1e-6)

    def test_strap_orientation_does_not_change_angle(self):
        profile = np.r_[np.zeros(300), np.full(50, 90.0), np.zeros(300)]
        a, time = gravity_stream(profile, np.array([0.0, -1.0, 0.0]))
        b, _ = gravity_stream(profile, np.array([0.0, 0.6, -0.8]))
        np.testing.assert_allclose(arm_angle_deg(a, time), arm_angle_deg(b, time), atol=1e-6)

    def test_confirm_arm_raise_keeps_only_raised_peaks(self):
        n = 1000
        frame = pd.DataFrame({"seconds_elapsed": np.arange(n) / 100, ARM_ANGLE_COLUMN: np.full(n, 10.0)})
        frame.loc[190:210, ARM_ANGLE_COLUMN] = 110.0
        reading = PeakReading(np.array([200, 600]), np.array([2.0, 6.0]), np.array([20.0, 20.0]),
                              np.array([15.0, 15.0]))
        kept = confirm_arm_raise(frame, reading, min_angle_deg=60)
        np.testing.assert_array_equal(kept.indices, [200])

    def test_missing_arm_angle_column_is_an_error(self):
        frame = pd.DataFrame({"seconds_elapsed": [0.0, 0.01]})
        reading = PeakReading(np.array([0]), np.array([0.0]), np.array([1.0]), np.array([1.0]))
        with self.assertRaises(ValueError):
            confirm_arm_raise(frame, reading)


if __name__ == "__main__":
    unittest.main()
