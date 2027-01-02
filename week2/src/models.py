"""Week 2: supervised models and evaluation for the Telco churn dataset.

Classification predicts Churn (0/1). Regression predicts MonthlyCharges in dollars.
Every split, encoder and scaler is fitted on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import (
    BINARY_FEATURES, BINARY_MAP, TARGET, align_columns, drop_redundant_columns,
    encode_features, scale_features, split_data,
)

RANDOM_STATE = 42
CV_FOLDS = 5


def build_classification_data(clean_df: pd.DataFrame, test_size: float = 0.2) -> dict:
    """Same preprocessing as Week 1: encode on train, drop copies, scale numeric."""
    train_df, test_df = split_data(clean_df, test_size=test_size, random_state=RANDOM_STATE)
    X_train, y_train = encode_features(train_df)
    X_test, y_test = encode_features(test_df)
    X_train, X_test = align_columns(X_train, X_test)
    X_train, X_test, removed = drop_redundant_columns(X_train, X_test)
    X_train, X_test, scaler = scale_features(X_train, X_test)
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "removed_redundant": removed, "scaler": scaler,
    }


def encode_regression_features(df: pd.DataFrame):
    """Predict MonthlyCharges from the customer profile and subscribed services."""
    y = df["MonthlyCharges"].astype(float)
    work = df.drop(columns=["customerID", "MonthlyCharges", "TotalCharges", TARGET]).copy()
    work["SeniorCitizen"] = work["SeniorCitizen"].map({0: "No", 1: "Yes"})
    for col in BINARY_FEATURES:
        unknown = set(work[col].unique()) - set(BINARY_MAP)
        if unknown:
            raise ValueError(f"Unexpected values in {col}: {unknown}")
        work[col] = work[col].map(BINARY_MAP).astype(int)
    X = pd.get_dummies(work, drop_first=True, dtype=int)
    return X, y


def build_regression_data(clean_df: pd.DataFrame, test_size: float = 0.2) -> dict:
    train_df, test_df = split_data(clean_df, test_size=test_size, random_state=RANDOM_STATE)
    X_train, y_train = encode_regression_features(train_df)
    X_test, y_test = encode_regression_features(test_df)
    X_train, X_test = align_columns(X_train, X_test)
    X_train, X_test, removed = drop_redundant_columns(X_train, X_test)

    X_train = X_train.copy()
    X_test = X_test.copy()
    scaler = StandardScaler()
    X_train[["tenure"]] = scaler.fit_transform(X_train[["tenure"]])
    X_test[["tenure"]] = scaler.transform(X_test[["tenure"]])
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "removed_redundant": removed, "scaler": scaler,
    }


def classifier_specs() -> dict:
    # class_weight="balanced" offsets the 73/27 class split for models that support it.
    # max_depth / min_samples_leaf / k were chosen with 5-fold CV on the training split.
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, class_weight="balanced",
            random_state=RANDOM_STATE),
        "KNN (k=45)": KNeighborsClassifier(n_neighbors=45, weights="distance"),
    }


def regressor_specs() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE),
    }


def classification_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def regression_metrics(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_classifiers(data: dict, specs: dict | None = None) -> dict:
    specs = specs or classifier_specs()
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, model in specs.items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = classification_metrics(y_test, y_pred, y_proba)
        metrics["cv_roc_auc_mean"] = float(cv_auc.mean())
        metrics["cv_roc_auc_std"] = float(cv_auc.std())
        results[name] = {
            "model": model,
            "metrics": metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        }
    return results


def evaluate_regressors(data: dict, specs: dict | None = None) -> dict:
    specs = specs or regressor_specs()
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, model in specs.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = regression_metrics(y_test, y_pred)
        metrics["cv_r2_mean"] = float(cv_r2.mean())
        metrics["cv_r2_std"] = float(cv_r2.std())
        results[name] = {
            "model": model,
            "metrics": metrics,
            "y_true": y_test.to_numpy(),
            "y_pred": y_pred,
        }
    return results


def feature_importance_tables(clf_results: dict, reg_results: dict) -> dict:
    rf = clf_results["Random Forest"]["model"]
    lr = clf_results["Logistic Regression"]["model"]
    clf_features = list(clf_results["Random Forest"]["model"].feature_names_in_)
    rf_imp = sorted(zip(clf_features, rf.feature_importances_), key=lambda p: p[1], reverse=True)

    lr_coef = sorted(zip(clf_features, lr.coef_[0]), key=lambda p: abs(p[1]), reverse=True)

    reg_rf = reg_results["Random Forest"]["model"]
    reg_features = list(reg_rf.feature_names_in_)
    reg_rf_imp = sorted(zip(reg_features, reg_rf.feature_importances_), key=lambda p: p[1], reverse=True)
    return {
        "classification_rf_importance": [(k, round(float(v), 4)) for k, v in rf_imp],
        "classification_lr_coefficients": [(k, round(float(v), 4)) for k, v in lr_coef],
        "regression_rf_importance": [(k, round(float(v), 4)) for k, v in reg_rf_imp],
    }
