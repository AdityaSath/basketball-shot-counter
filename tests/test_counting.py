"""Test class-specific peak routing on synthetic magnitude events."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from basketball_shots.counting import count_recording, detect_peaks


class CountingTests(unittest.TestCase):
    def make_frame(self):
        time = np.arange(1000) / 100
        return pd.DataFrame({"seconds_elapsed": time, "accel_magnitude": np.zeros(1000),
                             "gyro_magnitude": np.zeros(1000), "edge_affected": False})

    def test_separate_sensor_counts_and_no_filename_label_dependence(self):
        frame = self.make_frame()
        frame.loc[[100, 400, 700], "accel_magnitude"] = 10
        frame.loc[[200, 600], "gyro_magnitude"] = 5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unlabeled.csv"
            frame.to_csv(path, index=False)
            result = count_recording(path, shot_type="layup")
        self.assertEqual(result["accel"].count, 3)
        self.assertEqual(result["gyro"].count, 2)
        np.testing.assert_allclose(result["accel"].times_s, [1, 4, 7])

    def test_distance_collapses_close_peaks_and_accepts_exact_boundary(self):
        frame = self.make_frame()
        frame.loc[[100, 150, 350], "accel_magnitude"] = [9, 10, 10]
        result = detect_peaks(frame, "accel_magnitude", "layup")
        np.testing.assert_allclose(result.times_s, [1.5, 3.5])

    def test_edge_peak_does_not_suppress_interior_peak(self):
        frame = self.make_frame()
        frame.loc[:49, "edge_affected"] = True
        frame.loc[20, "accel_magnitude"] = 20
        frame.loc[100, "accel_magnitude"] = 10
        result = detect_peaks(frame, "accel_magnitude", "layup")
        np.testing.assert_allclose(result.times_s, [1.0])

    def test_direct_height_and_distance_parameters(self):
        frame = self.make_frame()
        frame.loc[[100, 200, 300, 600], "accel_magnitude"] = [6, 8, 4, 5.5]
        result = detect_peaks(frame, "accel_magnitude", "layup")
        np.testing.assert_allclose(result.times_s, [2, 6])

    def test_all_flagged_edge_samples_return_zero(self):
        frame = self.make_frame()
        frame["edge_affected"] = True
        self.assertEqual(detect_peaks(frame, "accel_magnitude", "layup").count, 0)

    def test_flat_background_and_small_fluctuations_produce_zero(self):
        frame = self.make_frame()
        frame["accel_magnitude"] = 2 + .1 * np.sin(np.arange(len(frame)))
        self.assertEqual(detect_peaks(frame, "accel_magnitude", "layup").count, 0)

    def test_rejects_nonfinite_irregular_and_axis_inputs(self):
        frame = self.make_frame()
        with self.assertRaises(ValueError):
            detect_peaks(frame, "gyro_x", "layup")
        frame.loc[100, "accel_magnitude"] = np.nan
        with self.assertRaises(ValueError):
            detect_peaks(frame, "accel_magnitude", "layup")
        frame = self.make_frame()
        frame.loc[100, "seconds_elapsed"] += .002
        with self.assertRaises(ValueError):
            detect_peaks(frame, "accel_magnitude", "layup")

    def test_shot_type_selects_different_height_rules(self):
        frame = self.make_frame()
        frame.loc[[100, 400, 750], "accel_magnitude"] = [7, 9, 12]
        self.assertEqual(detect_peaks(frame, "accel_magnitude", "layup").count, 3)
        self.assertEqual(detect_peaks(frame, "accel_magnitude", "free_throw").count, 2)
        self.assertEqual(detect_peaks(frame, "accel_magnitude", "three_pointer").count, 1)

    def test_shot_type_selects_different_distance_rules(self):
        frame = self.make_frame()
        frame.loc[[100, 350, 700], "gyro_magnitude"] = [6, 7, 8]
        self.assertEqual(detect_peaks(frame, "gyro_magnitude", "layup").count, 3)
        self.assertEqual(detect_peaks(frame, "gyro_magnitude", "free_throw").count, 2)
        self.assertEqual(detect_peaks(frame, "gyro_magnitude", "three_pointer").count, 2)

    def test_unknown_type_never_silently_uses_a_detector(self):
        with self.assertRaisesRegex(ValueError, "shot_type"):
            detect_peaks(self.make_frame(), "accel_magnitude", "unknown")
