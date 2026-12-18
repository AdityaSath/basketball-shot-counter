"""Tests for ml/segment_windows.py. Run from repo root: python3 -m unittest discover -s ml/tests"""

from pathlib import Path
import sys
import tempfile
import unittest

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

import numpy as np
import pandas as pd

import common
from common import PRE_SAMPLES, SIGNALS, SMOOTHED_DIR, WINDOW_SAMPLES
from segment_windows import build_windows, cut_window, segment_recording


def synthetic_frame(n: int = 1000) -> pd.DataFrame:
    """Each signal equals sample index (+ offset), so window contents are easy to check."""
    i = np.arange(n, dtype=float)
    return pd.DataFrame({
        "seconds_elapsed": i / 100,
        "accel_magnitude": i,
        "gyro_magnitude": i + 10_000,
        "edge_affected": False,
        "arm_angle_deg": i + 20_000,
        # Raw-axis-like columns that must never appear in the windows.
        "accel_x": -1.0, "accel_y": -2.0, "accel_z": -3.0,
    })


class CutWindowTests(unittest.TestCase):
    def test_length_and_peak_position(self):
        values = np.arange(1000, dtype=float)
        window, padded = cut_window(values, 500)
        self.assertEqual(len(window), WINDOW_SAMPLES)
        self.assertEqual(window[PRE_SAMPLES], 500)
        self.assertEqual(window[0], 350)
        self.assertEqual(window[-1], 599)
        self.assertFalse(padded)

    def test_edge_padding_at_start(self):
        values = np.arange(1000, dtype=float)
        window, padded = cut_window(values, 20)
        self.assertTrue(padded)
        self.assertEqual(len(window), WINDOW_SAMPLES)
        np.testing.assert_array_equal(window[:131], 0.0)  # samples -130..0 repeat the first value
        self.assertEqual(window[PRE_SAMPLES], 20)
        self.assertEqual(window[-1], 119)

    def test_edge_padding_at_end(self):
        values = np.arange(1000, dtype=float)
        window, padded = cut_window(values, 950)
        self.assertTrue(padded)
        self.assertEqual(window[PRE_SAMPLES], 950)
        np.testing.assert_array_equal(window[PRE_SAMPLES + 49:], 999.0)  # repeat the last value
        self.assertEqual(window[0], 800)

    def test_exact_fit_is_not_padded(self):
        values = np.arange(250, dtype=float)
        _, padded = cut_window(values, PRE_SAMPLES)
        self.assertFalse(padded)


class SegmentRecordingTests(unittest.TestCase):
    def test_shapes_order_ids_and_signals(self):
        frame = synthetic_frame()
        rows, signals = segment_recording(frame, np.array([600, 10, 990]), "rec", "neal", "layup")
        self.assertEqual(signals.shape, (3, len(SIGNALS), WINDOW_SAMPLES))
        self.assertEqual([r["window_id"] for r in rows], ["rec__01", "rec__02", "rec__03"])
        self.assertEqual([r["peak_time_s"] for r in rows], [0.1, 6.0, 9.9])  # sorted by time
        self.assertEqual([r["edge_padded"] for r in rows], [True, False, True])
        self.assertTrue(all(r["recording_detected_count"] == 3 for r in rows))
        self.assertAlmostEqual(rows[1]["start_s"], 4.5)
        self.assertAlmostEqual(rows[1]["end_s"], 6.99)
        # Channel order = SIGNALS; peak value sits at index 150 in each channel.
        np.testing.assert_array_equal(signals[1, :, PRE_SAMPLES], [600, 10_600, 20_600])
        # No raw-axis values anywhere.
        self.assertFalse(np.isin([-1.0, -2.0, -3.0], signals).any())

    def test_signals_constant_excludes_raw_axes(self):
        self.assertEqual(SIGNALS, ("accel_magnitude", "gyro_magnitude", "arm_angle_deg"))
        self.assertFalse(any(axis in name for name in SIGNALS for axis in ("_x", "_y", "_z")))


class LabelMappingTests(unittest.TestCase):
    def test_labels_and_players_come_from_label_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Filenames deliberately disagree with the labels to prove the label file wins.
            for rec in ("neal_layup_x", "jayant_free_y"):
                frame = synthetic_frame(3000)
                frame["accel_magnitude"] = 0.5
                frame["gyro_magnitude"] = 0.1
                frame["arm_angle_deg"] = 5.0
                frame.drop(columns=["accel_x", "accel_y", "accel_z"]).to_csv(tmp / f"{rec}.csv", index=False)
            labels = tmp / "labels.csv"
            labels.write_text("recording_id,participant,shot_type,label_source\n"
                              "neal_layup_x,aditya,three_pointer,test\n"
                              "jayant_free_y,neal,free_throw,test\n")
            from unittest import mock
            import segment_windows

            fake_shots = mock.Mock(indices=np.array([500, 1500]), heights=np.array([20.0, 25.0]))
            with mock.patch.object(segment_windows, "count_recording", return_value={"shots": fake_shots}):
                index, signals = build_windows(tmp, labels)
        self.assertEqual(signals.shape, (4, 3, WINDOW_SAMPLES))
        by_rec = index.groupby("recording_id")[["player", "shot_type"]].first()
        self.assertEqual(tuple(by_rec.loc["neal_layup_x"]), ("aditya", "three_pointer"))
        self.assertEqual(tuple(by_rec.loc["jayant_free_y"]), ("neal", "free_throw"))


@unittest.skipUnless(SMOOTHED_DIR.exists() and any(SMOOTHED_DIR.glob("*.csv")),
                     "data/smoothed not generated (run python3 scripts/process_data.py)")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index, cls.signals = build_windows()

    def test_totals_and_shapes(self):
        self.assertEqual(len(self.index), 125)
        self.assertEqual(self.signals.shape, (125, 3, WINDOW_SAMPLES))
        self.assertTrue(np.isfinite(self.signals).all())
        self.assertTrue(self.index.window_id.is_unique)

    def test_class_and_player_counts(self):
        self.assertEqual(self.index.shot_type.value_counts().to_dict(),
                         {"three_pointer": 43, "layup": 41, "free_throw": 41})
        self.assertEqual(self.index.player.value_counts().to_dict(),
                         {"aditya": 64, "jayant": 31, "neal": 30})
        table = pd.crosstab(self.index.player, self.index.shot_type)
        self.assertEqual(table.loc["aditya"].to_dict(),
                         {"free_throw": 21, "layup": 21, "three_pointer": 22})
        self.assertEqual(table.loc["jayant"].to_dict(),
                         {"free_throw": 10, "layup": 10, "three_pointer": 11})
        self.assertEqual(table.loc["neal"].to_dict(),
                         {"free_throw": 10, "layup": 10, "three_pointer": 10})

    def test_peak_is_at_window_center_index(self):
        # Accel at index 150 equals the detected peak height.
        np.testing.assert_allclose(self.signals[:, 0, PRE_SAMPLES], self.index.peak_height, atol=1e-3)

    def test_saved_files_match_if_present(self):
        if not (common.WINDOWS_CSV.exists() and common.WINDOWS_NPZ.exists()):
            self.skipTest("ml/data outputs not generated yet")
        index, signals = common.load_windows()
        self.assertEqual(index.window_id.tolist(), self.index.window_id.tolist())
        np.testing.assert_allclose(signals, self.signals)


if __name__ == "__main__":
    unittest.main()
