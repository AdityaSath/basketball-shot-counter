"""Test the single, shot-type-independent peak routine on synthetic magnitude events."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from basketball_shots.counting import count_recording, detect_peaks


def add_bump(frame, column, center, height, sigma=8):
    """Add a smooth Gaussian bump; sigma=8 samples gives ~19-sample half-height width."""
    index = np.arange(len(frame))
    frame[column] += height * np.exp(-0.5 * ((index - center) / sigma) ** 2)


class CountingTests(unittest.TestCase):
    def make_frame(self, n=1000):
        time = np.arange(n) / 100
        return pd.DataFrame({"seconds_elapsed": time, "accel_magnitude": np.zeros(n),
                             "gyro_magnitude": np.zeros(n), "edge_affected": False})

    def test_separate_sensor_counts_without_shot_type(self):
        frame = self.make_frame()
        for center in (100, 400, 700):
            add_bump(frame, "accel_magnitude", center, 20)
        for center in (200, 600):
            add_bump(frame, "gyro_magnitude", center, 8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unlabeled.csv"
            frame.to_csv(path, index=False)
            result = count_recording(path)
        self.assertEqual(result["accel"].count, 3)
        self.assertEqual(result["gyro"].count, 2)
        np.testing.assert_allclose(result["accel"].times_s, [1, 4, 7])
        self.assertNotIn("shot_type", result)

    def test_distance_collapses_close_peaks_and_accepts_exact_boundary(self):
        frame = self.make_frame()
        add_bump(frame, "accel_magnitude", 100, 18)
        add_bump(frame, "accel_magnitude", 160, 20)  # 0.6 s later: same shot, keep taller
        add_bump(frame, "accel_magnitude", 360, 20)  # exactly 200 samples later: separate shot
        result = detect_peaks(frame, "accel_magnitude")
        np.testing.assert_allclose(result.times_s, [1.6, 3.6])

    def test_edge_peak_does_not_suppress_interior_peak(self):
        frame = self.make_frame()
        frame.loc[:79, "edge_affected"] = True
        add_bump(frame, "accel_magnitude", 30, 30)
        add_bump(frame, "accel_magnitude", 150, 20)
        result = detect_peaks(frame, "accel_magnitude")
        np.testing.assert_allclose(result.times_s, [1.5])

    def test_height_and_prominence_thresholds(self):
        frame = self.make_frame()
        for center, height in ((100, 11), (350, 15), (600, 30), (850, 9)):
            add_bump(frame, "accel_magnitude", center, height)
        result = detect_peaks(frame, "accel_magnitude")
        np.testing.assert_allclose(result.times_s, [3.5, 6.0])

    def test_accel_width_rejects_narrow_blips(self):
        frame = self.make_frame()
        frame.loc[200, "accel_magnitude"] = 30  # one-sample spike: too narrow for a shot
        add_bump(frame, "accel_magnitude", 600, 30)
        result = detect_peaks(frame, "accel_magnitude")
        np.testing.assert_allclose(result.times_s, [6.0])

    def test_gyro_has_no_width_rule(self):
        frame = self.make_frame()
        add_bump(frame, "gyro_magnitude", 300, 10, sigma=3)  # narrow but real-sized gyro peak
        self.assertEqual(detect_peaks(frame, "gyro_magnitude").count, 1)

    def test_all_flagged_edge_samples_return_zero(self):
        frame = self.make_frame()
        frame["edge_affected"] = True
        self.assertEqual(detect_peaks(frame, "accel_magnitude").count, 0)

    def test_flat_background_and_small_fluctuations_produce_zero(self):
        frame = self.make_frame()
        frame["accel_magnitude"] = 2 + .1 * np.sin(np.arange(len(frame)))
        frame["gyro_magnitude"] = 1 + .5 * np.sin(np.arange(len(frame)) / 10)
        self.assertEqual(detect_peaks(frame, "accel_magnitude").count, 0)
        self.assertEqual(detect_peaks(frame, "gyro_magnitude").count, 0)

    def test_rejects_nonfinite_irregular_and_axis_inputs(self):
        frame = self.make_frame()
        with self.assertRaises(ValueError):
            detect_peaks(frame, "gyro_x")
        frame.loc[100, "accel_magnitude"] = np.nan
        with self.assertRaises(ValueError):
            detect_peaks(frame, "accel_magnitude")
        frame = self.make_frame()
        frame.loc[100, "seconds_elapsed"] += .002
        with self.assertRaises(ValueError):
            detect_peaks(frame, "accel_magnitude")

    def test_gyro_duration_confirms_shots_and_rejects_flicks(self):
        frame = self.make_frame()
        add_bump(frame, "accel_magnitude", 200, 25)
        add_bump(frame, "accel_magnitude", 700, 20)
        add_bump(frame, "gyro_magnitude", 200, 9, sigma=30)  # long rotation: a shot
        add_bump(frame, "gyro_magnitude", 700, 6, sigma=4)   # brief flick: not a shot
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.csv"
            frame.to_csv(path, index=False)
            result = count_recording(path)
        self.assertEqual(result["accel"].count, 2)
        np.testing.assert_allclose(result["shots"].times_s, [2.0])

    def test_count_recording_applies_arm_check_when_arm_angle_present(self):
        frame = self.make_frame()
        for center in (200, 700):
            add_bump(frame, "accel_magnitude", center, 25)
            add_bump(frame, "gyro_magnitude", center, 9, sigma=30)
        frame["arm_angle_deg"] = 10.0
        frame.loc[180:220, "arm_angle_deg"] = 110.0  # arm raised only for the first spike
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "with_arm.csv"
            frame.to_csv(path, index=False)
            result = count_recording(path)
        self.assertEqual(result["accel"].count, 2)
        np.testing.assert_allclose(result["shots"].times_s, [2.0])
