"""Check that every Stage 5 classifier receives only its permitted features."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import CLASSES, ROOT, load_features
from predict_recording import predict_recording
from run_models import build_pipeline
from run_models import PARAM_GRIDS
from run_sensors import SENSOR_SUBSETS, select_sensor_features, sensor_grid


class SensorSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, _, _, _ = load_features()

    def test_expected_feature_counts(self):
        expected = {"accel": 35, "gyro": 34, "arm": 35, "accel_gyro": 72,
                    "accel_arm": 71, "gyro_arm": 69, "all": 108}
        for subset, count in expected.items():
            with self.subTest(subset=subset):
                selected = select_sensor_features(self.X, subset)
                self.assertEqual(selected.shape, (125, count))
                self.assertTrue(selected.index.equals(self.X.index))

    def test_no_features_from_missing_sensors(self):
        dependencies = {"corr_accel_gyro": {"accel", "gyro"},
                        "lag_accel_gyro_s": {"accel", "gyro"},
                        "ratio_gyro_accel_peak": {"accel", "gyro"},
                        "corr_accel_arm": {"accel", "arm"}}
        for subset, sensors in SENSOR_SUBSETS.items():
            selected = select_sensor_features(self.X, subset)
            for name in self.X.columns:
                needed = dependencies.get(name, {name.split("_", 1)[0]})
                self.assertEqual(name in selected.columns, needed <= set(sensors), (subset, name))

    def test_all_preserves_original_feature_order_and_values(self):
        self.assertTrue(select_sensor_features(self.X, "all").equals(self.X))

    def test_k_is_capped_without_changing_the_rf_grid(self):
        for subset in SENSOR_SUBSETS:
            n = select_sensor_features(self.X, subset).shape[1]
            grid = sensor_grid(n)
            for name, values in grid.items():
                if name == "select__k":
                    self.assertIn("all", values)
                    self.assertTrue(all(k == "all" or 1 <= k < n for k in values))
                else:
                    self.assertEqual(values, PARAM_GRIDS["rf"][name])
        self.assertEqual(sensor_grid(108), PARAM_GRIDS["rf"])
        self.assertEqual(sensor_grid(8)["select__k"], ["all"])

    def test_raw_recording_to_classified_events(self):
        X, y, players, _ = load_features()
        train = players != "aditya"
        selected = select_sensor_features(X, "accel")
        forest = build_pipeline("rf").set_params(select__k=10, model__n_estimators=5)
        forest.fit(selected.loc[train], y.loc[train])
        raw = ROOT / "data" / "raw" / "aditya_free_throws_10_-2026-12-11_21-41-43"
        result = predict_recording(raw, forest, list(selected.columns))
        self.assertEqual(len(result), 10)
        self.assertTrue(result.peak_time_s.is_monotonic_increasing)
        self.assertTrue(set(result.predicted_shot_type) <= set(CLASSES))


if __name__ == "__main__":
    unittest.main()
