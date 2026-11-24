"""Publication-Quality Visualizations for Diabetes Research Project.

All plots adhere to academic publication standards:
- 300 DPI resolution
- Consistent clean aesthetic (seaborn-whitegrid style)
- Accessible color palettes
- Explicit axis labels, units, and titles
"""
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

# Global visual style settings
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_target_distribution(df: pd.DataFrame, target: str, save_path: Path) -> None:
    """Plot target variable distribution with exact counts and proportions."""
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df[target].value_counts(dropna=False).sort_index()
    total = len(df)
    labels = ["Non-Diabetic (0)", "Diabetic (1)"]
    if df[target].isna().sum() > 0:
        labels.append("Missing")
    
    palette = ["#2b5c8f", "#d95f02"]
    bars = ax.bar(labels[:len(counts)], counts.values, color=palette[:len(counts)], edgecolor="black", width=0.55)
    
    for bar in bars:
        h = bar.get_height()
        pct = (h / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + (total * 0.015),
            f"{int(h):,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
        
    ax.set_title("Diabetes Status Distribution (Target Variable)", pad=15)
    ax.set_ylabel("Number of Individuals")
    ax.set_ylim(0, max(counts.values) * 1.18)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_missing_values(quality_df: pd.DataFrame, save_path: Path, top_n: int = 15) -> None:
    """Plot features with the highest percentage of missing values."""
    top_missing = quality_df.sort_values("missing_pct", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        data=top_missing,
        y="feature",
        x="missing_pct",
        color="#c0392b",
        ax=ax,
        edgecolor="black",
    )
    ax.set_title(f"Top {top_n} Features by Missingness (%)", pad=12)
    ax.set_xlabel("Missing Values (%)")
    ax.set_ylabel("Feature Name")
    ax.set_xlim(0, max(top_missing["missing_pct"].max() * 1.15, 10))
    for p in ax.patches:
        width = p.get_width()
        ax.annotate(f"{width:.1f}%", (width + 0.3, p.get_y() + p.get_height() / 2),
                    va="center", fontsize=9)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, features: List[str], save_path: Path) -> None:
    """Plot correlation heatmap for selected continuous variables."""
    numeric_df = df[features].select_dtypes(include=np.number).dropna()
    corr = numeric_df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=0.8,
        vmin=-0.8,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.75, "label": "Spearman Correlation Coefficient"},
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix of Key Clinical & Lifestyle Factors", pad=15)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_clinical_group_comparisons(df: pd.DataFrame, target: str, features: List[str], save_path: Path) -> None:
    """Plot boxplots comparing clinical indicators between diabetic and non-diabetic groups."""
    valid_df = df[df[target].notna()].copy()
    valid_df["Status"] = valid_df[target].map({0: "Non-Diabetic", 1: "Diabetic"})
    n_features = len(features)
    ncols = 2
    nrows = int(np.ceil(n_features / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, nrows * 3.8))
    axes = np.array(axes).flatten()

    palette = {"Non-Diabetic": "#2b5c8f", "Diabetic": "#d95f02"}
    for idx, feature in enumerate(features):
        ax = axes[idx]
        sns.boxplot(
            data=valid_df,
            x="Status",
            y=feature,
            hue="Status",
            legend=False,
            palette=palette,
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"},
            ax=ax,
            width=0.45,
            fliersize=1.5,
        )
        ax.set_title(f"{feature.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(feature)

    for idx in range(n_features, len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle("Clinical & Lifestyle Factor Comparisons by Diabetes Status (RQ1)", fontsize=13, y=1.01)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_permutation_importance(ranking_a: pd.DataFrame, ranking_b: pd.DataFrame, save_path: Path, top_n: int = 12) -> None:
    """Plot comparative permutation importance between Feature Set A and Feature Set B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True)

    top_a = ranking_a.head(top_n).sort_values("permutation_importance_mean", ascending=True)
    ax1.barh(
        top_a["feature"],
        top_a["permutation_importance_mean"],
        xerr=top_a["permutation_importance_std"],
        color="#2b5c8f",
        edgecolor="black",
        capsize=3,
        alpha=0.85,
    )
    ax1.set_title(f"Feature Set A (Top {top_n} Permutation Importance)", fontsize=12)
    ax1.set_xlabel("Mean Decrease in ROC-AUC")
    ax1.axvline(0, color="gray", linestyle="--", linewidth=0.8)

    top_b = ranking_b.head(top_n).sort_values("permutation_importance_mean", ascending=True)
    ax2.barh(
        top_b["feature"],
        top_b["permutation_importance_mean"],
        xerr=top_b["permutation_importance_std"],
        color="#27ae60",
        edgecolor="black",
        capsize=3,
        alpha=0.85,
    )
    ax2.set_title(f"Feature Set B (Top {top_n} Extended Clinical Features)", fontsize=12)
    ax2.set_xlabel("Mean Decrease in ROC-AUC")
    ax2.axvline(0, color="gray", linestyle="--", linewidth=0.8)

    fig.suptitle("Permutation Feature Importance Ranking (XAI Feature Selection)", fontsize=13, y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_feature_stability(stability_df: pd.DataFrame, save_path: Path, top_n: int = 15) -> None:
    """Plot feature stability across Cross-Validation folds."""
    top_df = stability_df.head(top_n).sort_values("permutation_importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))

    y_pos = np.arange(len(top_df))
    bars = ax.barh(
        y_pos,
        top_df["permutation_importance_mean"],
        xerr=top_df["permutation_importance_std"],
        color="#34495e",
        edgecolor="black",
        capsize=3,
        alpha=0.85,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["feature"])
    ax.set_xlabel("Mean Decrease in ROC-AUC across Folds")
    ax.set_title(f"Top {top_n} Feature Importance Stability Across 5 Cross-Validation Folds", pad=12)

    # Annotate stability score
    for idx, (_, row) in enumerate(top_df.iterrows()):
        ax.text(
            row["permutation_importance_mean"] + row["permutation_importance_std"] + 0.001,
            idx,
            f"Stability: {row['stability_score'] * 100:.0f}%",
            va="center", fontsize=8.5, color="#2c3e50",
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_shap_summary(shap_values: np.ndarray, X_transformed_df: pd.DataFrame, save_path: Path, max_display: int = 15) -> None:
    """Generate and save SHAP Beeswarm Summary Plot."""
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_transformed_df,
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Beeswarm Summary Plot (Random Forest - Feature Set B)", pad=15, fontsize=12)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_odds_ratios_forest(logit_results: pd.DataFrame, save_path: Path, p_threshold: float = 0.05) -> None:
    """Plot Forest Plot of Odds Ratios with 95% Confidence Intervals (RQ2)."""
    # Exclude constant
    clean_results = logit_results[logit_results["feature"] != "const"].copy()
    clean_results = clean_results.sort_values("odds_ratio", ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(6, len(clean_results) * 0.32)))
    y_pos = np.arange(len(clean_results))

    for idx, (_, row) in enumerate(clean_results.iterrows()):
        p_val = row["p_value"]
        or_val = row["odds_ratio"]
        ci_low = row["ci_lower_or"]
        ci_high = row["ci_upper_or"]
        color = (
            "#d95f02" if p_val < p_threshold and or_val > 1 else
            "#2b5c8f" if p_val < p_threshold and or_val < 1 else "#7f8c8d"
        )
        ax.errorbar(
            or_val,
            idx,
            xerr=[[max(0, or_val - ci_low)], [max(0, ci_high - or_val)]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3.5,
            markersize=5,
        )

    ax.axvline(1.0, color="red", linestyle="--", linewidth=1, alpha=0.8, label="Null Effect (OR=1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(clean_results["feature"])
    ax.set_xlabel("Adjusted Odds Ratio (95% CI) [Log-scale]")
    ax.set_xscale("log")
    ax.set_title("Multivariable Logistic Regression: Adjusted Odds Ratios for Diabetes Status (RQ2)", pad=12)
    ax.legend(loc="lower right")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_curves(models_dict: Dict[str, tuple], X_test: pd.DataFrame, y_test: pd.Series, save_path: Path) -> None:
    """Plot ROC curves for all model combinations."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"LR-A": "#3498db", "RF-A": "#2980b9", "LR-B": "#e67e22", "RF-B": "#d35400"}
    styles = {"LR-A": "--", "RF-A": "-", "LR-B": "--", "RF-B": "-"}

    for name, (model, features) in models_dict.items():
        y_prob = model.predict_proba(X_test[features])[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score_val = model.score(X_test[features], y_test)  # or metrics
        from sklearn.metrics import roc_auc_score
        auc_val = roc_auc_score(y_test, y_prob)
        ax.plot(
            fpr, tpr,
            label=f"{name} (AUC = {auc_val:.3f})",
            color=colors.get(name, "black"),
            linestyle=styles.get(name, "-"),
            linewidth=2,
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Classifier (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves Comparison (RQ3)", pad=12)
    ax.legend(loc="lower right", frameon=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pr_curves(models_dict: Dict[str, tuple], X_test: pd.DataFrame, y_test: pd.Series, save_path: Path) -> None:
    """Plot Precision-Recall curves for all model combinations."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"LR-A": "#3498db", "RF-A": "#2980b9", "LR-B": "#e67e22", "RF-B": "#d35400"}
    styles = {"LR-A": "--", "RF-A": "-", "LR-B": "--", "RF-B": "-"}
    from sklearn.metrics import average_precision_score

    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linestyle=":", label=f"Baseline Proportion ({baseline:.2f})")

    for name, (model, features) in models_dict.items():
        y_prob = model.predict_proba(X_test[features])[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        ax.plot(
            recall, precision,
            label=f"{name} (PR-AUC = {pr_auc:.3f})",
            color=colors.get(name, "black"),
            linestyle=styles.get(name, "-"),
            linewidth=2,
        )

    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_title("Precision-Recall (PR) Curves Comparison (RQ3)", pad=12)
    ax.legend(loc="upper right", frameon=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrices(models_dict: Dict[str, tuple], X_test: pd.DataFrame, y_test: pd.Series, save_path: Path) -> None:
    """Plot 2x2 grid of confusion matrices for the 4 primary models."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, (name, (model, features)) in enumerate(models_dict.items()):
        ax = axes[idx]
        y_pred = model.predict(X_test[features])
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
        )
        ax.set_title(f"Model: {name}", fontsize=12)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_xticklabels(["Non-Diabetic", "Diabetic"])
        ax.set_yticklabels(["Non-Diabetic", "Diabetic"])

    fig.suptitle("Confusion Matrices on Test Set (Threshold = 0.50)", fontsize=13, y=1.01)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_model_comparison_bars(results_df: pd.DataFrame, save_path: Path) -> None:
    """Plot bar chart comparing model metrics between Feature Set A and Feature Set B."""
    melted = results_df.melt(
        id_vars=["model", "feature_group"],
        value_vars=["roc_auc", "pr_auc", "f1", "accuracy", "specificity"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Model_Group"] = melted["model"].map({
        "logistic_regression": "Logistic Reg",
        "random_forest": "Random Forest",
    }) + " (Set " + melted["feature_group"] + ")"

    fig, ax = plt.subplots(figsize=(11, 6))
    palette = ["#3498db", "#2980b9", "#e67e22", "#d35400"]
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model_Group",
        palette=palette,
        edgecolor="black",
        ax=ax,
    )

    ax.set_ylim(0, 1.05)
    ax.set_title("Classification Performance Comparison: Feature Set A vs. Feature Set B (RQ3)", pad=15)
    ax.set_ylabel("Evaluation Metric Score")
    ax.set_xlabel("")
    ax.legend(title="Model & Feature Set", bbox_to_anchor=(1.02, 1), loc="upper left")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
