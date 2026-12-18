"""Tests for the CV scheme builders in ml/common.py. Run from repo root:
python3 -m unittest discover -s ml/tests"""

from pathlib import Path
import sys
import unittest

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

import numpy as np

import common
from common import CLASSES, PLAYERS, SCHEMES, inner_splits, load_features, make_inner_cv, outer_folds


class CVSchemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.groups, cls.meta = load_features()
        cls.y_arr = cls.y.to_numpy()
        cls.g_arr = cls.groups.to_numpy()
        cls.folds = {s: list(outer_folds(cls.X, cls.y, cls.groups, s)) for s in SCHEMES}

    def test_unknown_scheme_rejected(self):
        with self.assertRaises(ValueError):
            list(outer_folds(self.X, self.y, self.groups, "random"))
        with self.assertRaises(ValueError):
            make_inner_cv("loo")

    def test_every_window_tested_exactly_once_per_scheme(self):
        n = len(self.X)
        for scheme, folds in self.folds.items():
            counts = np.zeros(n, dtype=int)
            for f in folds:
                counts[f.test_idx] += 1
                self.assertEqual(len(np.intersect1d(f.train_idx, f.test_idx)), 0)
                self.assertEqual(len(f.train_idx) + len(f.test_idx), n)
            self.assertTrue((counts == 1).all(), scheme)

    def test_group_no_player_in_both_train_and_test(self):
        for f in self.folds["group"]:
            train_players = set(self.g_arr[f.train_idx])
            test_players = set(self.g_arr[f.test_idx])
            self.assertEqual(test_players, {f.test_player})
            self.assertFalse(train_players & test_players)
            self.assertEqual(len(train_players), 2)

    def test_group_each_player_is_test_set_once(self):
        tested = [f.test_player for f in self.folds["group"]]
        self.assertEqual(sorted(tested), sorted(PLAYERS))
        self.assertEqual([f.fold for f in self.folds["group"]], [1, 2, 3])
        sizes = {f.test_player: len(f.test_idx) for f in self.folds["group"]}
        self.assertEqual(sizes, {"aditya": 64, "jayant": 31, "neal": 30})

    def test_group_inner_folds_never_contain_outer_test_player(self):
        for f in self.folds["group"]:
            g_train = self.g_arr[f.train_idx]
            inner = inner_splits(self.X.iloc[f.train_idx], self.y_arr[f.train_idx], g_train, "group")
            self.assertEqual(len(inner), 2)
            val_players = []
            for tr, va in inner:
                # Inner indices are positions inside the outer training set.
                self.assertFalse(set(g_train[tr]) & set(g_train[va]))
                self.assertNotIn(f.test_player, set(g_train[tr]) | set(g_train[va]))
                self.assertEqual(len(set(g_train[va])), 1)
                val_players.append(g_train[va][0])
            self.assertEqual(sorted(val_players), sorted(set(g_train)))

    def test_stratified_class_proportions_within_one_window(self):
        n = len(self.y_arr)
        for f in self.folds["stratified"]:
            test_y = self.y_arr[f.test_idx]
            for cls in CLASSES:
                expected = (self.y_arr == cls).sum() * len(test_y) / n
                self.assertLessEqual(abs((test_y == cls).sum() - expected), 1.0, (f.fold, cls))
        self.assertEqual(len(self.folds["stratified"]), 5)
        self.assertTrue(all(f.test_player is None for f in self.folds["stratified"]))

    def test_stratified_reproducible_with_seed(self):
        again = list(outer_folds(self.X, self.y, self.groups, "stratified"))
        for a, b in zip(self.folds["stratified"], again):
            np.testing.assert_array_equal(a.test_idx, b.test_idx)
        inner_a = inner_splits(self.X, self.y_arr, self.g_arr, "stratified")
        inner_b = inner_splits(self.X, self.y_arr, self.g_arr, "stratified")
        for (ta, va), (tb, vb) in zip(inner_a, inner_b):
            np.testing.assert_array_equal(va, vb)

    def test_stratified_is_shuffled(self):
        # Without shuffling, fold 1 would be the first 25 rows (all one recording).
        first = self.folds["stratified"][0].test_idx
        self.assertGreater(len(set(self.meta.recording_id.iloc[first])), 3)


if __name__ == "__main__":
    unittest.main()
