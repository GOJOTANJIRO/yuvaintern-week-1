"""Checks for the preprocessing logic. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_raw  # noqa: E402
from src.preprocessing import (  # noqa: E402
    BINARY_FEATURES, NUMERIC_FEATURES, TARGET, align_columns, clean_data,
    drop_identifier, drop_redundant_columns, encode_features, iqr_outliers,
    scale_features, split_data,
)


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw()
        cls.clean, cls.log = clean_data(cls.raw)

    def test_clean_converts_totalcharges_and_imputes_blank_as_zero(self):
        self.assertTrue(pd.api.types.is_numeric_dtype(self.clean["TotalCharges"]))
        self.assertEqual(int(self.clean.isna().sum().sum()), 0)
        self.assertEqual(self.clean.shape, (7043, 21))
        self.assertEqual(self.log["totalcharges_blank"], 11)
        imputed = self.clean.loc[self.clean["tenure"] == 0, "TotalCharges"]
        self.assertTrue((imputed == 0).all())
        self.assertEqual(len(self.raw), 7043)

    def test_clean_refuses_to_guess_totalcharges_for_nonzero_tenure(self):
        bad = self.raw.copy()
        row = bad.index[bad["tenure"] > 0][0]
        bad.loc[row, "TotalCharges"] = " "
        with self.assertRaises(ValueError):
            clean_data(bad)

    def test_clean_drops_duplicate_rows(self):
        dup = pd.concat([self.raw, self.raw.iloc[[0]]], ignore_index=True)
        cleaned, log = clean_data(dup)
        self.assertEqual(log["duplicates_removed"], 1)
        self.assertEqual(len(cleaned), len(self.raw))

    def test_identifier_is_removed_before_modelling(self):
        selected = drop_identifier(self.clean)
        self.assertNotIn("customerID", selected.columns)
        self.assertEqual(selected.shape[1], 20)

    def test_split_is_disjoint_and_stratified(self):
        train, test = split_data(self.clean, test_size=0.2, random_state=42)
        self.assertEqual(len(train), 5634)
        self.assertEqual(len(test), 1409)
        self.assertTrue(set(train["customerID"]).isdisjoint(set(test["customerID"])))
        train_rate = train[TARGET].eq("Yes").mean()
        test_rate = test[TARGET].eq("Yes").mean()
        self.assertAlmostEqual(float(train_rate), float(test_rate), places=2)
        self.assertAlmostEqual(float(train_rate), 0.2654, places=3)

    def test_encode_features_is_numeric_and_target_is_binary(self):
        train, _ = split_data(drop_identifier(self.clean))
        X, y = encode_features(train)
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertEqual(int(y.sum()), int((train[TARGET] == "Yes").sum()))
        self.assertEqual(int(X.select_dtypes(include="object").shape[1]), 0)
        for col in BINARY_FEATURES:
            self.assertEqual(set(X[col].unique()), {0, 1})

    def test_redundant_one_hot_copies_are_dropped(self):
        X_train = pd.DataFrame({
            "PhoneService": [1, 1, 0, 0],
            "MultipleLines_No phone service": [0, 0, 1, 1],   # inverse copy
            "InternetService_No": [0, 1, 0, 1],
            "OnlineSecurity_No internet service": [0, 1, 0, 1],  # exact copy
            "tenure": [10, 20, 30, 40],
        })
        X_test = X_train.iloc[[0, 1]].copy()
        kept_train, kept_test, removed = drop_redundant_columns(X_train, X_test)
        self.assertEqual(list(kept_train.columns), ["PhoneService", "InternetService_No", "tenure"])
        self.assertEqual(list(kept_test.columns), list(kept_train.columns))
        removed_cols = {col for col, _ in removed}
        self.assertEqual(removed_cols, {"MultipleLines_No phone service", "OnlineSecurity_No internet service"})

    def test_align_columns_fills_unseen_category_with_zero(self):
        train = pd.DataFrame({"Contract_One year": [0, 1], "tenure": [1, 2]})
        test = pd.DataFrame({"Contract_Two year": [1, 0], "tenure": [3, 4]})
        train_aligned, test_aligned = align_columns(train, test)
        self.assertEqual(list(test_aligned.columns), list(train_aligned.columns))
        self.assertTrue((test_aligned["Contract_One year"] == 0).all())

    def test_scaler_is_fit_on_train_only(self):
        selected = drop_identifier(self.clean)
        train, test = split_data(selected)
        X_train, y_train = encode_features(train)
        X_test, y_test = encode_features(test)
        X_train, X_test = align_columns(X_train, X_test)
        X_train, X_test, removed = drop_redundant_columns(X_train, X_test)
        self.assertEqual(len(removed), 7)
        self.assertEqual(X_train.shape[1], 23)

        before = X_train[NUMERIC_FEATURES].copy()
        scaled_train, scaled_test, scaler = scale_features(X_train, X_test)

        np.testing.assert_allclose(scaled_train[NUMERIC_FEATURES].mean(), 0, atol=1e-9)
        np.testing.assert_allclose(scaled_train[NUMERIC_FEATURES].std(ddof=0), 1, atol=1e-9)
        np.testing.assert_allclose(scaler.mean_, before.mean().to_numpy())

        # Test rows use training statistics, so their mean is not forced to zero.
        expected_test = (X_test[NUMERIC_FEATURES] - before.mean()) / before.std(ddof=0)
        np.testing.assert_allclose(scaled_test[NUMERIC_FEATURES], expected_test, atol=1e-9)
        self.assertGreater(abs(float(scaled_test["TotalCharges"].mean())), 1e-3)

    def test_iqr_flags_obvious_outlier_only(self):
        series = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 1000])
        stats = iqr_outliers(series)
        self.assertEqual(stats["count"], 1)
        self.assertGreater(stats["upper"], 18)


if __name__ == "__main__":
    unittest.main()
