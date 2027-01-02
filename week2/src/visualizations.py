"""Charts for the Week 2 report (Agg backend writes PNG files)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

sns.set_theme(style="whitegrid", font_scale=1.0)
BLUE, RED, TEAL, GREY = "#3B6EA5", "#D1495B", "#2A9D8F", "#8D99AE"
MODEL_COLORS = [BLUE, RED, TEAL, "#E9A13B"]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: dict, y_test, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8))
    for ax, (name, result) in zip(axes.flat, results.items()):
        cm = sk_confusion_matrix(y_test, result["y_pred"], labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"],
                    ax=ax, annot_kws={"size": 13})
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion matrices on the test set (1,409 customers)", y=1.01)
    _save(fig, outdir / "01_confusion_matrices.png")


def plot_roc_curves(results: dict, y_test, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for (name, result), color in zip(results.items(), MODEL_COLORS):
        fpr, tpr, _ = roc_curve(y_test, result["y_proba"])
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=GREY, linewidth=1,
            label="Random guess (AUC = 0.500)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, outdir / "02_roc_curves.png")


def plot_classification_comparison(metrics_df: pd.DataFrame, outdir: Path) -> None:
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    table = metrics_df.set_index("model")[cols]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    sns.heatmap(table, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1,
                linewidths=0.5, cbar_kws={"label": "Score"}, ax=ax)
    ax.set_title("Classification metrics on the test set")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, outdir / "03_classification_comparison.png")


def plot_feature_importance(rf_importance: list, lr_coefficients: list,
                            outdir: Path, top_n: int = 12) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    rf = pd.DataFrame(rf_importance[:top_n], columns=["feature", "value"]).iloc[::-1]
    axes[0].barh(rf["feature"], rf["value"], color=TEAL)
    axes[0].set_title("Random Forest: impurity-based importance")
    axes[0].set_xlabel("Importance")
    for i, v in enumerate(rf["value"]):
        axes[0].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)

    lr = pd.DataFrame(lr_coefficients[:top_n], columns=["feature", "value"]).iloc[::-1]
    colors = [RED if v > 0 else BLUE for v in lr["value"]]
    axes[1].barh(lr["feature"], lr["value"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Logistic Regression: coefficients (positive = more churn)")
    axes[1].set_xlabel("Standardised coefficient")
    for i, v in enumerate(lr["value"]):
        axes[1].text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}",
                     va="center", ha="left" if v >= 0 else "right", fontsize=8)

    fig.suptitle(f"Top {top_n} features in the two most interpretable classifiers", y=1.02)
    _save(fig, outdir / "04_feature_importance.png")


def plot_regression_predictions(reg_results: dict, metrics_df: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    y_test = None
    for ax, (name, result) in zip(axes, reg_results.items()):
        y_pred = result["y_pred"]
        y_true = result["y_true"]
        y_test = y_true
        ax.scatter(y_true, y_pred, s=12, alpha=0.35, color=BLUE, edgecolors="none")
        lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], color=RED, linestyle="--", linewidth=1.2)
        m = metrics_df.set_index("model").loc[name]
        ax.set_title(f"{name}\nR² = {m['r2']:.4f}, RMSE = ${m['rmse']:.2f}")
        ax.set_xlabel("Actual MonthlyCharges ($)")
        ax.set_ylabel("Predicted MonthlyCharges ($)")
    fig.suptitle("Regression predictions against actual monthly charges (test set)", y=1.02)
    _save(fig, outdir / "05_regression_predicted_vs_actual.png")


def plot_regression_comparison(metrics_df: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    models = metrics_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.36
    axes[0].bar(x - width / 2, metrics_df["mae"], width, label="MAE", color=BLUE)
    axes[0].bar(x + width / 2, metrics_df["rmse"], width, label="RMSE", color=RED)
    for i, row in metrics_df.iterrows():
        axes[0].text(i - width / 2, row["mae"] + 0.08, f"${row['mae']:.2f}", ha="center", fontsize=8)
        axes[0].text(i + width / 2, row["rmse"] + 0.08, f"${row['rmse']:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, models)
    axes[0].set_ylabel("Error (dollars)")
    axes[0].set_title("MAE and RMSE (lower is better)")
    axes[0].legend(fontsize=8)

    bars = axes[1].bar(x, metrics_df["r2"], width=0.5, color=TEAL)
    for rect, v in zip(bars, metrics_df["r2"]):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.005, f"{v:.4f}",
                     ha="center", fontsize=8)
    axes[1].set_xticks(x, models)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("R²")
    axes[1].set_title("R² (higher is better, max 1.0)")
    fig.suptitle("Regression model comparison on the test set", y=1.02)
    _save(fig, outdir / "06_regression_comparison.png")


def plot_residuals(reg_results: dict, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, result) in zip(axes, reg_results.items()):
        y_pred, y_true = result["y_pred"], result["y_true"]
        residuals = y_pred - y_true
        ax.scatter(y_pred, residuals, s=12, alpha=0.35, color=BLUE, edgecolors="none")
        ax.axhline(0, color=RED, linestyle="--", linewidth=1.2)
        ax.set_title(name)
        ax.set_xlabel("Predicted MonthlyCharges ($)")
        ax.set_ylabel("Residual: predicted − actual ($)")
    fig.suptitle("Residual plots on the test set", y=1.02)
    _save(fig, outdir / "07_regression_residuals.png")


def make_all_plots(clf_results: dict, reg_results: dict, metrics_clf: pd.DataFrame,
                   metrics_reg: pd.DataFrame, importance: dict, y_test_clf, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(clf_results, y_test_clf, outdir)
    plot_roc_curves(clf_results, y_test_clf, outdir)
    plot_classification_comparison(metrics_clf, outdir)
    plot_feature_importance(importance["classification_rf_importance"],
                            importance["classification_lr_coefficients"], outdir)
    plot_regression_predictions(reg_results, metrics_reg, outdir)
    plot_regression_comparison(metrics_reg, outdir)
    plot_residuals(reg_results, outdir)
