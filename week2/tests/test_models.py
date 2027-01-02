"""Checks for the Week 2 model and evaluation logic.

Run from the repository root: python -m unittest discover -s week2/tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "week2"))

from src.data_loader import load_raw  # noqa: E402
from src.preprocessing import clean_data  # noqa: E402
from week2.src.models import (  # noqa: E402
    build_classification_data, build_regression_data, classification_metrics,
    evaluate_classifiers, evaluate_regressors, regression_metrics,
)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean, _ = clean_data(load_raw())
        cls.clf = build_classification_data(clean)
        cls.reg = build_regression_data(clean)

    def test_classification_split_matches_week1_shape_and_is_disjoint(self):
        self.assertEqual(self.clf["X_train"].shape, (5634, 23))
        self.assertEqual(self.clf["X_test"].shape, (1409, 23))
        self.assertEqual(list(self.clf["X_train"].columns), list(self.clf["X_test"].columns))
        self.assertEqual(set(self.clf["y_train"].unique()), {0, 1})
        self.assertEqual(int(self.clf["y_test"].sum()), 374)

    def test_regression_target_is_not_in_features(self):
        for col in ("MonthlyCharges", "TotalCharges", "customerID", "Churn"):
            self.assertNotIn(col, self.reg["X_train"].columns)
        self.assertEqual(self.reg["X_train"].shape, (5634, 21))
        self.assertEqual(self.reg["X_train"].shape[1], self.reg["X_test"].shape[1])
        self.assertAlmostEqual(float(self.reg["X_train"]["tenure"].mean()), 0, places=9)
        self.assertAlmostEqual(float(self.reg["X_train"]["tenure"].std(ddof=0)), 1, places=9)

    def test_classification_metrics_on_known_case(self):
        y_true = [0, 1, 1, 0, 1]
        y_pred = [0, 1, 0, 0, 1]
        proba = [0.1, 0.9, 0.4, 0.2, 0.8]
        m = classification_metrics(y_true, y_pred, proba)
        self.assertAlmostEqual(m["accuracy"], 0.8)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 0.8)
        self.assertAlmostEqual(m["roc_auc"], 1.0)

    def test_regression_metrics_on_known_case(self):
        m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
        self.assertAlmostEqual(m["mae"], 2 / 3)
        self.assertAlmostEqual(m["rmse"], np.sqrt(4 / 3))
        self.assertAlmostEqual(m["r2"], 1 - 4 / 2)

    def test_every_classifier_returns_valid_scores_and_beats_chance(self):
        results = evaluate_classifiers(self.clf)
        self.assertEqual(len(results), 4)
        for name, result in results.items():
            m = result["metrics"]
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                self.assertGreaterEqual(m[key], 0.0, name)
                self.assertLessEqual(m[key], 1.0, name)
            self.assertGreater(m["roc_auc"], 0.75, name)
            self.assertEqual(np.asarray(result["y_pred"]).shape, (1409,))
            self.assertEqual(result["confusion_matrix"][0][0] + result["confusion_matrix"][0][1]
                             + result["confusion_matrix"][1][0] + result["confusion_matrix"][1][1], 1409)

    def test_every_regressor_beats_mean_baseline(self):
        results = evaluate_regressors(self.reg)
        self.assertEqual(len(results), 3)
        baseline = regression_metrics(self.reg["y_test"],
                                      np.full(len(self.reg["y_test"]), self.reg["y_train"].mean()))
        for name, result in results.items():
            self.assertGreater(result["metrics"]["r2"], 0.9, name)
            self.assertLess(result["metrics"]["rmse"], baseline["rmse"], name)


if __name__ == "__main__":
    unittest.main()
