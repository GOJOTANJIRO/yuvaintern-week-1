"""Week 1 task: clean and preprocess the Telco Customer Churn sample dataset.

Run from the project root:  python main.py
Outputs: outputs/cleaned_telco_churn.csv, outputs/train_processed.csv,
         outputs/test_processed.csv, outputs/summary.json, outputs/plots/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_loader import load_raw
from src.preprocessing import (
    ID_COLUMN, NUMERIC_FEATURES, TARGET, align_columns, clean_data,
    drop_identifier, drop_redundant_columns, encode_features, iqr_outliers,
    scale_features, split_data,
)
from src.visualizations import make_all_plots

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "plots").mkdir(exist_ok=True)

    raw = load_raw()
    clean, clean_log = clean_data(raw)
    clean.to_csv(OUTPUTS / "cleaned_telco_churn.csv", index=False)

    # EDA numbers
    numeric_summary = clean[NUMERIC_FEATURES].describe().T.round(2)
    target_counts = clean[TARGET].value_counts()
    outlier_stats = {col: iqr_outliers(clean[col]) for col in NUMERIC_FEATURES}

    # Feature selection -> split -> encode (fit on train) -> align -> scale (fit on train)
    selected = drop_identifier(clean)
    train_df, test_df = split_data(selected)

    X_train, y_train = encode_features(train_df)
    X_test, y_test = encode_features(test_df)
    X_train, X_test = align_columns(X_train, X_test)
    X_train, X_test, redundant = drop_redundant_columns(X_train, X_test)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    train_out = X_train_scaled.copy()
    train_out[TARGET] = y_train.values
    test_out = X_test_scaled.copy()
    test_out[TARGET] = y_test.values
    train_out.to_csv(OUTPUTS / "train_processed.csv", index=False)
    test_out.to_csv(OUTPUTS / "test_processed.csv", index=False)

    make_all_plots(raw, clean, X_train_scaled, X_train, y_train, OUTPUTS / "plots")

    encoded_categoricals = [c for c in X_train.columns if c not in NUMERIC_FEATURES]
    summary = {
        "raw_shape": list(raw.shape),
        "clean_shape": list(clean.shape),
        "clean_log": clean_log,
        "target_counts": {k: int(v) for k, v in target_counts.items()},
        "target_pct": {k: round(100 * v / len(clean), 2) for k, v in target_counts.items()},
        "numeric_summary": numeric_summary.to_dict(orient="index"),
        "outliers": outlier_stats,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "engineered_columns_before_encoding": int(selected.shape[1] - 1),
        "encoded_feature_count": int(X_train.shape[1]),
        "encoded_categorical_columns": encoded_categoricals,
        "encoded_categorical_count": int(len(encoded_categoricals)),
        "redundant_columns_removed": redundant,
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "scaler_mean": dict(zip(NUMERIC_FEATURES, [round(float(v), 4) for v in scaler.mean_])),
        "scaler_std": dict(zip(NUMERIC_FEATURES, [round(float(v), 4) for v in scaler.scale_])),
        "scaled_train_means": {c: round(float(X_train_scaled[c].mean()), 6) for c in NUMERIC_FEATURES},
        "scaled_train_stds": {c: round(float(X_train_scaled[c].std(ddof=0)), 6) for c in NUMERIC_FEATURES},
        "correlations_with_churn": {
            k: round(float(v), 3)
            for k, v in X_train.corrwith(y_train).sort_values(key=abs, ascending=False).items()
        },
        "id_dropped": ID_COLUMN not in X_train.columns,
    }
    (OUTPUTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Raw shape:            ", raw.shape)
    print("Clean shape:          ", clean.shape)
    print("Cleaning log:         ", clean_log)
    print("Target counts:        ", summary["target_counts"], summary["target_pct"])
    print("Numeric summary:\n", numeric_summary.to_string())
    print("IQR outliers:         ", {k: (v["count"], v["pct"]) for k, v in outlier_stats.items()})
    print("Train / test rows:    ", len(X_train), "/", len(X_test))
    print("Encoded feature count:", X_train.shape[1], "(numeric 3 + categorical", len(encoded_categoricals), ")")
    print("One-hot columns:      ", encoded_categoricals)
    print("Redundant columns dropped:", redundant)
    print("Churn rate train/test:", summary["train_churn_rate"], summary["test_churn_rate"])
    print("Scaler mean:          ", summary["scaler_mean"])
    print("Scaler std:           ", summary["scaler_std"])
    print("Top churn correlations:")
    for k, v in list(summary["correlations_with_churn"].items())[:12]:
        print(f"  {k:42s} {v:+.3f}")
    print("Wrote outputs to", OUTPUTS)


if __name__ == "__main__":
    main()
