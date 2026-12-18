"""Tests for Stage 4 (ml/run_models.py). Fast: tiny grids, n_jobs=1. Run from repo root:
python3 -m unittest discover -s ml/tests"""

from pathlib import Path
import sys
import unittest
from unittest import mock

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import run_models
from common import PLAYERS, load_features, outer_folds

TINY_GRIDS = {
    "dt": {"select__k": [5, "all"], "model__max_depth": [2]},
    "knn": {"select__k": [5], "model__n_neighbors": [3, 15]},
    "rf": {"select__k": [5], "model__n_estimators": [10], "model__max_depth": [3]},
}


class RecordingGridSearchCV(GridSearchCV):
    """GridSearchCV that remembers which rows (by DataFrame index) it was fit on."""
    fitted_on = []

    def fit(self, X, y=None, **kw):
        RecordingGridSearchCV.fitted_on.append({"index": np.asarray(X.index), "cv": list(self.cv)})
        return super().fit(X, y, **kw)


class PipelineTests(unittest.TestCase):
    def test_select_first_and_scaler_only_for_knn(self):
        for model in run_models.MODELS:
            pipe = run_models.build_pipeline(model)
            self.assertIsInstance(pipe.steps[0][1], SelectKBest, model)
            self.assertEqual(pipe.steps[0][0], "select")
            has_scaler = any(isinstance(step, StandardScaler) for _, step in pipe.steps)
            self.assertEqual(has_scaler, model == "knn", model)
            self.assertEqual(pipe.steps[-1][0], "model")

    def test_grids_match_spec(self):
        for model, grid in run_models.PARAM_GRIDS.items():
            self.assertEqual(grid["select__k"], [10, 20, 40, "all"], model)
            run_models.build_pipeline(model).set_params(**{k: v[0] for k, v in grid.items()})
        self.assertEqual(run_models.PARAM_GRIDS["dt"]["model__max_depth"], list(range(1, 11)) + [None])
        self.assertEqual(run_models.PARAM_GRIDS["knn"]["model__n_neighbors"], [1, 3, 5, 7, 9, 11, 15])
        self.assertEqual(run_models.PARAM_GRIDS["rf"]["model__n_estimators"], [50, 100, 200, 500])

    def test_knn_guard(self):
        splits = [(np.arange(10), np.arange(10, 20))]
        with self.assertRaises(ValueError):
            run_models.check_knn_grid({"model__n_neighbors": [3, 15]}, splits)
        run_models.check_knn_grid({"model__n_neighbors": [3, 9]}, splits)

    def test_macro_scorers_match_builtin(self):
        X, y, _, _ = load_features()
        pipe = run_models.build_pipeline("dt").set_params(select__k=10, model__max_depth=2).fit(X, y)
        for name in ("f1_macro", "precision_macro", "recall_macro"):
            self.assertAlmostEqual(run_models.SCORING[name](pipe, X, y), get_scorer(name)(pipe, X, y))


class FeatureMappingTests(unittest.TestCase):
    def test_selected_features_map_back_to_names(self):
        # Synthetic data: only columns "b" and "d" carry the class; selection must name exactly them.
        rng = np.random.default_rng(0)
        y = pd.Series(np.repeat(["layup", "free_throw", "three_pointer"], 20))
        codes = y.map({"layup": 0, "free_throw": 1, "three_pointer": 2}).to_numpy()
        X = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
        X["b"] += codes * 10
        X["d"] -= codes * 5
        pipe = run_models.build_pipeline("rf").set_params(select__k=2, model__n_estimators=20).fit(X, y)
        mask = run_models.selected_feature_mask(pipe, X.shape[1])
        self.assertEqual(list(X.columns[mask]), ["b", "d"])
        imp = run_models.importance_in_original_space(pipe, X.shape[1])
        self.assertEqual(imp.shape, (5,))
        self.assertTrue(np.all(imp[~mask] == 0))
        self.assertAlmostEqual(imp.sum(), 1.0)
        np.testing.assert_allclose(imp[mask], pipe.named_steps["model"].feature_importances_)

    def test_k_all_selects_everything(self):
        X, y, _, _ = load_features()
        pipe = run_models.build_pipeline("dt").set_params(select__k="all", model__max_depth=2).fit(X, y)
        self.assertTrue(run_models.selected_feature_mask(pipe, X.shape[1]).all())


class NestedCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.groups, cls.meta = load_features()
        RecordingGridSearchCV.fitted_on = []
        with mock.patch.object(run_models, "GridSearchCV", RecordingGridSearchCV):
            cls.res = {m: run_models.nested_cv(cls.X, cls.y, cls.groups, m, "group", grid=TINY_GRIDS[m],
                                               n_jobs=1) for m in run_models.MODELS}
            cls.res_b = run_models.nested_cv(cls.X, cls.y, cls.groups, "dt", "stratified",
                                             grid=TINY_GRIDS["dt"], n_jobs=1)
        cls.records = list(RecordingGridSearchCV.fitted_on)

    def test_outer_test_player_never_in_gridsearch_fit(self):
        folds = list(outer_folds(self.X, self.y, self.groups, "group"))
        group_records = self.records[:3 * len(run_models.MODELS)]
        for i, rec in enumerate(group_records):
            f = folds[i % 3]
            fit_players = set(self.groups.loc[rec["index"]])
            self.assertNotIn(f.test_player, fit_players)
            self.assertEqual(fit_players, set(PLAYERS) - {f.test_player})
            self.assertEqual(len(np.intersect1d(rec["index"], self.X.index[f.test_idx])), 0)
            # inner splits index into the outer-training rows only, and validation = one whole player
            fit_groups = self.groups.loc[rec["index"]].to_numpy()
            self.assertEqual(len(rec["cv"]), 2)
            for tr, va in rec["cv"]:
                self.assertLess(max(tr.max(), va.max()), len(rec["index"]))
                self.assertEqual(len(set(fit_groups[va])), 1)
                self.assertFalse(set(fit_groups[tr]) & set(fit_groups[va]))

    def test_per_fold_schema(self):
        rows = pd.DataFrame(self.res["dt"]["rows"])
        expected = {"model", "scheme", "fold", "test_player", "n_train", "n_test", "select__k",
                    "model__max_depth", "n_selected", "val_f1_macro", "val_accuracy"}
        for split in ("train", "test"):
            expected |= {f"{split}_{m}" for m in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}
        self.assertTrue(expected <= set(rows.columns), expected - set(rows.columns))
        self.assertEqual(len(rows), 3)
        self.assertEqual(sorted(rows.test_player), sorted(PLAYERS))
        self.assertEqual(len(self.res_b["rows"]), 5)

    def test_outputs_consistent(self):
        for model, res in self.res.items():
            self.assertFalse(res["pooled"].isna().any(), model)          # every window predicted once
            self.assertEqual(res["masks"].shape, (3, self.X.shape[1]))
            self.assertIn("outer_fold", res["cv_results"].columns)
            for r, mask in zip(res["rows"], res["masks"]):
                self.assertEqual(r["n_selected"], mask.sum())
                k = r["select__k"]
                self.assertEqual(mask.sum(), self.X.shape[1] if k == "all" else int(k))
        self.assertEqual(self.res["rf"]["importances"].shape, (3, self.X.shape[1]))
        self.assertIsNone(self.res["dt"]["importances"])


if __name__ == "__main__":
    unittest.main()
