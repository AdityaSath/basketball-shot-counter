"""Magnitude-only processing, timing alignment, and selected filter behavior."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from basketball_shots.io import load_sensor
from basketball_shots.preprocessing import (
    MAGNITUDE_COLUMNS, OUTPUT_COLUMNS, ProcessingConfig, butterworth_filter, filter_frame,
    read_and_filter_recording, synchronize,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.config = ProcessingConfig()

    def write_sensor(self, path, time):
        # Reversed header order matches the real export; epoch integers exceed 2**53.
        pd.DataFrame({"time": np.full(len(time), 1797025221907743000, dtype=np.int64),
                      "seconds_elapsed": time, "z": 3 * time, "y": 2 * time,
                      "x": time}).to_csv(path, index=False)

    def test_loader_selects_axes_by_name_and_rejects_bad_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sensor.csv"
            times = np.arange(100) / 100
            self.write_sensor(path, times)
            stream = load_sensor(path)
            np.testing.assert_allclose(stream.axes, times[:, None] * [1, 2, 3])
            for bad_time in (np.r_[times[:50], times[49], times[51:]],
                             np.r_[times[:50], times[50:] + 1]):
                self.write_sensor(path, bad_time)
                with self.assertRaises(ValueError):
                    load_sensor(path)
            self.write_sensor(path, times)
            frame = pd.read_csv(path)
            frame.loc[10, "x"] = np.nan
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_sensor(path)

    def test_shared_span_keeps_sensor_alignment_and_time_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            streams = {}
            for name, start in (("accel", 0.033), ("gyro", 0.037)):
                path = Path(folder) / f"{name}.csv"
                self.write_sensor(path, start + np.arange(200) / 100)
                streams[name] = load_sensor(path)
            frame, _ = synchronize(streams, self.config)
            self.assertAlmostEqual(frame.seconds_elapsed.iloc[0], 0.037)
            self.assertLessEqual(frame.seconds_elapsed.iloc[-1], streams["accel"].time[-1])
            np.testing.assert_allclose(np.diff(frame.seconds_elapsed), 0.01, atol=1e-14)
            np.testing.assert_allclose(frame.accel_magnitude, frame.gyro_magnitude, atol=1e-12)
            self.assertEqual(list(frame.columns), ["seconds_elapsed", *MAGNITUDE_COLUMNS])

    def test_filters_preserve_constant_magnitudes_and_export_no_axes(self):
        values = np.tile([np.sqrt(14), np.sqrt(77)], (1000, 1))
        frame = pd.DataFrame(values, columns=MAGNITUDE_COLUMNS)
        frame.insert(0, "seconds_elapsed", np.arange(len(frame)) / 100)
        frame["accel_x"] = 9999.0  # An extra/legacy axis must not enter outputs.
        result = filter_frame(frame, self.config)
        np.testing.assert_allclose(result[list(MAGNITUDE_COLUMNS)], values, atol=1e-10)
        self.assertEqual(tuple(result.columns), OUTPUT_COLUMNS)
        self.assertTrue(result.edge_affected.iloc[0])
        self.assertFalse(result.edge_affected.iloc[500])

    def test_lowpass_retains_motion_and_attenuates_high_frequency(self):
        time = np.arange(2000) / 100
        low, high = np.sin(2 * np.pi * 2 * time), np.sin(2 * np.pi * 30 * time)
        result = butterworth_filter((low + high)[:, None], cutoff_hz=10)[:, 0]
        interior = slice(100, -100)
        low_amplitude = 2 * np.mean(result[interior] * low[interior])
        high_amplitude = 2 * np.mean(result[interior] * high[interior])
        self.assertGreater(low_amplitude, 0.98)
        self.assertLess(abs(high_amplitude), 0.01)

    def test_selected_acceleration_cutoff_is_independent_of_gyro(self):
        time = np.arange(2000) / 100
        values = np.tile((2 + .5 * np.sin(2 * np.pi * 8 * time))[:, None], (1, 2))
        frame = pd.DataFrame(values, columns=MAGNITUDE_COLUMNS)
        frame.insert(0, "seconds_elapsed", time)
        result = filter_frame(frame, self.config)
        interior = slice(100, -100)
        # Default 5 Hz acceleration filter strongly suppresses 8 Hz; the
        # selected 10 Hz gyro filter retains most of that component.
        self.assertLess(np.std(result.accel_magnitude.iloc[interior]), .025)
        self.assertGreater(np.std(result.gyro_magnitude.iloc[interior]), .3)

    def test_read_and_filter_recording_runs_complete_selected_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for filename in ("Accelerometer.csv", "Gyroscope.csv"):
                self.write_sensor(directory / filename, np.arange(400) / 100)
            originals = {p.name: p.read_bytes() for p in directory.iterdir()}
            frame, quality = read_and_filter_recording(directory)
            self.assertEqual(set(quality), {"accel", "gyro"})
            self.assertEqual(len(frame), 400)
            self.assertEqual(tuple(frame.columns), OUTPUT_COLUMNS)
            self.assertTrue(np.isfinite(frame.select_dtypes(include="number")).all().all())
            for name, content in originals.items():
                self.assertEqual((directory / name).read_bytes(), content)

    def test_downsampling_suppresses_aliasing(self):
        with tempfile.TemporaryDirectory() as folder:
            time = np.arange(4000) / 200
            path = Path(folder) / "sensor.csv"
            self.write_sensor(path, time)
            frame = pd.read_csv(path)
            frame["x"] = 1 + .5 * np.sin(2 * np.pi * 80 * time)
            frame[["y", "z"]] = 0.0
            frame.to_csv(path, index=False)
            streams = {name: load_sensor(path) for name in ("accel", "gyro")}
            output, qa = synchronize(streams, self.config)
            self.assertTrue(qa["accel"]["anti_alias_applied"])
            self.assertLess(np.sqrt(np.mean((output.accel_magnitude.iloc[100:-100] - 1) ** 2)), 0.01)

    def test_compute_magnitude_before_resampling_and_filtering(self):
        # Rotating vectors have constant magnitude. Filtering/interpolating axes
        # first would shrink the norm, particularly at these high frequencies.
        for sample_rate, rotation_hz in ((50, 20), (200, 80)):
            with self.subTest(sample_rate=sample_rate), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                time = np.arange(sample_rate * 4) / sample_rate
                source = pd.DataFrame({"seconds_elapsed": time,
                                       "x": np.cos(2 * np.pi * rotation_hz * time),
                                       "y": np.sin(2 * np.pi * rotation_hz * time),
                                       "z": np.zeros(len(time))})
                for filename in ("Accelerometer.csv", "Gyroscope.csv"):
                    source.to_csv(directory / filename, index=False)
                output, _ = read_and_filter_recording(directory)
                np.testing.assert_allclose(output[list(MAGNITUDE_COLUMNS)], 1.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
