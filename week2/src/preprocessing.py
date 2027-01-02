"""Cleaning, feature selection, encoding and scaling for the Telco churn dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ID_COLUMN = "customerID"
TARGET = "Churn"
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Columns with exactly two sensible values. SeniorCitizen arrives as 0/1 but means No/Yes.
BINARY_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling",
]
BINARY_MAP = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix types, strip whitespace, drop duplicate rows and handle the blank TotalCharges."""
    log: dict = {"rows_raw": int(len(df)), "columns_raw": int(df.shape[1])}
    df = df.copy()

    text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    df[text_cols] = df[text_cols].apply(lambda s: s.str.strip())

    log["duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # TotalCharges is read as text because 11 rows contain a blank string.
    blank = df["TotalCharges"].eq("") | df["TotalCharges"].isna()
    log["totalcharges_blank"] = int(blank.sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = df["TotalCharges"].isna()
    log["totalcharges_missing"] = int(missing.sum())
    # All blanks belong to customers with tenure 0: no billing history, so the total is 0.
    if missing.any() and not (df.loc[missing, "tenure"] == 0).all():
        raise ValueError("TotalCharges is missing for a customer with non-zero tenure; review before imputing.")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    log["missing_values_after"] = int(df.isna().sum().sum())
    log["rows_clean"] = int(len(df))
    return df, log


def iqr_outliers(series: pd.Series, k: float = 1.5) -> dict:
    """Count values outside the Tukey fences; reports only, never drops rows."""
    q1, q3 = (float(v) for v in series.quantile([0.25, 0.75]))
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    mask = (series < lower) | (series > upper)
    return {
        "q1": q1, "q3": q3, "iqr": round(iqr, 2),
        "lower": round(lower, 2), "upper": round(upper, 2),
        "count": int(mask.sum()), "pct": round(100 * float(mask.mean()), 2),
    }


def drop_identifier(df: pd.DataFrame) -> pd.DataFrame:
    """customerID is unique per row and carries no predictive information."""
    return df.drop(columns=[ID_COLUMN])


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Binary columns -> 0/1, multi-category columns -> one-hot, target -> 0/1."""
    y = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    work = df.drop(columns=[c for c in (ID_COLUMN, TARGET) if c in df]).copy()

    work["SeniorCitizen"] = work["SeniorCitizen"].map({0: "No", 1: "Yes"})
    for col in BINARY_FEATURES:
        unknown = set(work[col].unique()) - set(BINARY_MAP)
        if unknown:
            raise ValueError(f"Unexpected values in {col}: {unknown}")
        work[col] = work[col].map(BINARY_MAP).astype(int)

    X = pd.get_dummies(work, drop_first=True, dtype=int)
    return X, y


def align_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Keep the training column order and fill any category unseen in training with 0."""
    return X_train, X_test.reindex(columns=X_train.columns, fill_value=0)


def drop_redundant_columns(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """One-hot encoding can create copies (e.g. 'No internet service' == InternetService_No).

    Keep the first occurrence of any column that is an exact copy or exact inverse of an
    earlier column in the training split; drop the same columns from test.
    """
    key_columns, removed = [], []
    for col in X_train.columns:
        values = X_train[col].to_numpy()
        duplicate_of = next(
            (kept for kept in key_columns
             if np.array_equal(values, X_train[kept].to_numpy())
             or np.array_equal(values, 1 - X_train[kept].to_numpy())),
            None,
        )
        if duplicate_of is None:
            key_columns.append(col)
        else:
            removed.append((col, duplicate_of))
    return X_train[key_columns].copy(), X_test[key_columns].copy(), removed


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, columns=NUMERIC_FEATURES):
    """Z-score scaling fitted on the training split only, then applied to test."""
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[columns] = scaler.fit_transform(X_train[columns])
    X_test[columns] = scaler.transform(X_test[columns])
    return X_train, X_test, scaler
