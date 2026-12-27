"""Charts used in the Week 1 report. Matplotlib only writes files (Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .preprocessing import NUMERIC_FEATURES, TARGET, iqr_outliers

sns.set_theme(style="whitegrid", font_scale=1.0)
BLUE, RED, GREY = "#3B6EA5", "#D1495B", "#6B7280"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def missing_values_plot(raw_df: pd.DataFrame, outdir: Path) -> None:
    missing = raw_df.isna().sum().astype(int)
    missing["TotalCharges"] = int((raw_df["TotalCharges"].astype(str).str.strip() == "").sum())
    missing = missing.sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [RED if v > 0 else "#C9CED6" for v in missing.values]
    ax.barh(missing.index, missing.values, color=colors)
    ax.set_xlabel("Rows with blank or missing values")
    ax.set_title("Missing values per column in the raw data")
    for i, v in enumerate(missing.values):
        if v:
            ax.text(v + 0.2, i, str(v), va="center", color=RED, fontweight="bold")
    _save(fig, outdir / "01_missing_values.png")


def target_balance_plot(df: pd.DataFrame, outdir: Path) -> None:
    counts = df[TARGET].value_counts().reindex(["No", "Yes"])
    pct = 100 * counts / counts.sum()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(counts.index, counts.values, color=[BLUE, RED], width=0.55)
    ax.set_ylabel("Customers")
    ax.set_title("Target distribution: Churn")
    ax.bar_label(bars, labels=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts, pct)], padding=4)
    ax.set_ylim(0, counts.max() * 1.18)
    _save(fig, outdir / "02_target_balance.png")


def numeric_distributions_plot(df: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col in zip(axes, NUMERIC_FEATURES):
        sns.histplot(df[col], bins=30, kde=True, color=BLUE, ax=ax)
        ax.axvline(df[col].mean(), color=RED, linestyle="--", linewidth=1.5,
                   label=f"mean = {df[col].mean():.1f}")
        ax.axvline(df[col].median(), color="#2A9D8F", linestyle=":", linewidth=1.5,
                   label=f"median = {df[col].median():.1f}")
        ax.set_title(col)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
    fig.suptitle("Distributions of numeric features after cleaning", y=1.02)
    _save(fig, outdir / "03_numeric_distributions.png")


def outliers_plot(df: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, col in zip(axes, NUMERIC_FEATURES):
        stats = iqr_outliers(df[col])
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, palette={"No": BLUE, "Yes": RED},
                    legend=False, width=0.5, ax=ax, fliersize=2.5)
        ax.set_title(f"{col}  (overall IQR outliers: {stats['count']})")
        ax.set_xlabel("Churn")
    fig.suptitle("Numeric features by churn, with IQR outlier counts", y=1.02)
    _save(fig, outdir / "04_outliers_boxplots.png")


def correlation_heatmap_plot(df: pd.DataFrame, outdir: Path) -> None:
    frame = pd.DataFrame({
        "tenure": df["tenure"],
        "MonthlyCharges": df["MonthlyCharges"],
        "TotalCharges": df["TotalCharges"],
        "SeniorCitizen": df["SeniorCitizen"],
        "Churn": df[TARGET].map({"Yes": 1, "No": 0}),
    })
    corr = frame.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation between numeric features and churn")
    _save(fig, outdir / "05_correlation_heatmap.png")


def churn_correlations_plot(X: pd.DataFrame, y: pd.Series, outdir: Path, top_n: int = 15) -> None:
    corr = X.corrwith(y).sort_values(key=abs, ascending=False).head(top_n)
    corr = corr.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = [RED if v > 0 else BLUE for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson correlation with Churn (1 = churned)")
    ax.set_title(f"Top {top_n} encoded features correlated with churn")
    for i, v in enumerate(corr.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    _save(fig, outdir / "06_churn_correlations.png")


def scaling_before_after_plot(clean_df: pd.DataFrame, scaled_train: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    before = clean_df[NUMERIC_FEATURES].melt(var_name="Feature", value_name="Value")
    sns.boxplot(data=before, x="Feature", y="Value", color="#C9CED6", ax=axes[0])
    axes[0].set_title("Before scaling (original units)")
    after = scaled_train[NUMERIC_FEATURES].melt(var_name="Feature", value_name="Value")
    sns.boxplot(data=after, x="Feature", y="Value", color="#9CC3E5", ax=axes[1])
    axes[1].axhline(0, color=RED, linestyle="--", linewidth=1, label="0")
    axes[1].axhline(1, color="#2A9D8F", linestyle=":", linewidth=1, label="+1")
    axes[1].set_title("After StandardScaler (fit on training split)")
    axes[1].set_ylabel("z-score")
    axes[1].legend(fontsize=8)
    fig.suptitle("Standardisation of numeric features", y=1.02)
    _save(fig, outdir / "07_scaling_before_after.png")


def make_all_plots(raw_df, clean_df, scaled_train, X_train, y_train, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    missing_values_plot(raw_df, outdir)
    target_balance_plot(clean_df, outdir)
    numeric_distributions_plot(clean_df, outdir)
    outliers_plot(clean_df, outdir)
    correlation_heatmap_plot(clean_df, outdir)
    churn_correlations_plot(X_train, y_train, outdir)
    scaling_before_after_plot(clean_df, scaled_train, outdir)
