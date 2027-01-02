"""Week 2 task: train and compare supervised ML models on the Telco churn data.

Run from the repository root:  python week2/run_week2.py
Outputs: week2/outputs/classification_metrics.csv, regression_metrics.csv,
         test prediction CSV files, summary.json, plots/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from src.data_loader import load_raw
from src.models import (
    CV_FOLDS, RANDOM_STATE, build_classification_data, build_regression_data,
    evaluate_classifiers, evaluate_regressors, feature_importance_tables,
    regression_metrics,
)
from src.preprocessing import clean_data
from src.visualizations import make_all_plots

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "plots").mkdir(exist_ok=True)

    raw = load_raw()
    clean, clean_log = clean_data(raw)

    clf_data = build_classification_data(clean)
    reg_data = build_regression_data(clean)

    clf_results = evaluate_classifiers(clf_data)
    reg_results = evaluate_regressors(reg_data)

    clf_cols = ["accuracy", "precision", "recall", "f1", "roc_auc",
                "cv_roc_auc_mean", "cv_roc_auc_std"]
    reg_cols = ["mae", "rmse", "r2", "cv_r2_mean", "cv_r2_std"]
    clf_metrics = pd.DataFrame(
        [{"model": name, **{c: r["metrics"][c] for c in clf_cols}} for name, r in clf_results.items()]
    ).round(4)
    reg_metrics = pd.DataFrame(
        [{"model": name, **{c: r["metrics"][c] for c in reg_cols}} for name, r in reg_results.items()]
    ).round(4)
    clf_metrics.to_csv(OUTPUTS / "classification_metrics.csv", index=False)
    reg_metrics.to_csv(OUTPUTS / "regression_metrics.csv", index=False)

    # Baselines for context: predict the majority class / the training mean.
    y_test_clf = clf_data["y_test"]
    majority_share = float(max(y_test_clf.mean(), 1 - y_test_clf.mean()))
    mean_pred = np.full(len(reg_data["y_test"]), float(reg_data["y_train"].mean()))
    mean_baseline = regression_metrics(reg_data["y_test"], mean_pred)

    importance = feature_importance_tables(clf_results, reg_results)

    # Save test predictions for inspection.
    pred_clf = pd.DataFrame({"y_true": y_test_clf.to_numpy()})
    for name, r in clf_results.items():
        pred_clf[f"{name}_proba"] = r["y_proba"]
        pred_clf[f"{name}_pred"] = r["y_pred"]
    pred_clf.to_csv(OUTPUTS / "classification_test_predictions.csv", index=False)

    pred_reg = pd.DataFrame({"actual_MonthlyCharges": reg_data["y_test"].to_numpy()})
    for name, r in reg_results.items():
        pred_reg[f"{name}_pred"] = r["y_pred"]
    pred_reg.to_csv(OUTPUTS / "regression_test_predictions.csv", index=False)

    make_all_plots(clf_results, reg_results, clf_metrics, reg_metrics,
                   importance, y_test_clf, OUTPUTS / "plots")

    summary = {
        "dataset": {
            "raw_shape": list(raw.shape),
            "clean_shape": list(clean.shape),
            "clean_log": clean_log,
            "test_rows": int(len(y_test_clf)),
            "test_churn_rate": round(float(y_test_clf.mean()), 4),
        },
        "setup": {
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "classification_features": int(clf_data["X_train"].shape[1]),
            "classification_feature_names": list(clf_data["X_train"].columns),
            "classification_redundant_removed": clf_data["removed_redundant"],
            "regression_features": int(reg_data["X_train"].shape[1]),
            "regression_feature_names": list(reg_data["X_train"].columns),
            "regression_redundant_removed": reg_data["removed_redundant"],
        },
        "classification_metrics": clf_metrics.to_dict(orient="records"),
        "classification_confusion_matrices": {
            name: r["confusion_matrix"] for name, r in clf_results.items()
        },
        "regression_metrics": reg_metrics.to_dict(orient="records"),
        "baselines": {
            "majority_class_accuracy": round(majority_share, 4),
            "regression_train_mean": round(float(reg_data["y_train"].mean()), 4),
            "regression_mean_baseline": {k: round(v, 4) for k, v in mean_baseline.items()},
        },
        "feature_importance": importance,
        "library_versions": {
            "pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,
        },
    }
    (OUTPUTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Classification (test set, %d rows, churn rate %.4f):" % (len(y_test_clf), y_test_clf.mean()))
    print(clf_metrics.to_string(index=False))
    print("\nMajority-class accuracy baseline: %.4f" % majority_share)
    print("\nRegression (target MonthlyCharges in dollars):")
    print(reg_metrics.to_string(index=False))
    print("Training-mean baseline: MAE %.4f, RMSE %.4f, R2 %.4f"
          % (mean_baseline["mae"], mean_baseline["rmse"], mean_baseline["r2"]))
    print("\nTop 8 Random Forest classification features:")
    for k, v in importance["classification_rf_importance"][:8]:
        print(f"  {k:38s} {v:.4f}")
    print("\nTop 8 Random Forest regression features:")
    for k, v in importance["regression_rf_importance"][:8]:
        print(f"  {k:38s} {v:.4f}")
    print("\nWrote outputs to", OUTPUTS)


if __name__ == "__main__":
    main()
