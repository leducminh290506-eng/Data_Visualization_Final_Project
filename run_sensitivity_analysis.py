"""Targeted RQ3 sensitivity analysis excluding review-flagged features."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.analysis.feature_selection import evaluate_cv_permutation_importance
from diabetes_project.config import DATA_PATH, RANDOM_STATE, TARGET
from diabetes_project.data.load_data import load_csv
from diabetes_project.data.validation import feature_eligibility
from diabetes_project.modeling.pipeline import (
    evaluate_model,
    make_model,
    paired_bootstrap_diff_ci,
)

OUTPUT_DIR = ROOT / "reports" / "sensitivity_analysis"
REVIEW_FLAGS_PATH = ROOT / "reports" / "tables" / "feature_review_flags.csv"
FEATURE_SELECTION_SAMPLE_SIZE = 8_000
N_SPLITS = 5
N_REPEATS = 3
N_BOOTSTRAP = 1_000
METRICS = (
    "roc_auc",
    "pr_auc",
)


def build_feature_sets(
    eligibility: pd.DataFrame,
    flagged_features: set[str],
) -> dict[str, list[str]]:
    """Build nested eligible feature candidates from training-only eligibility."""
    eligible = eligibility.loc[eligibility["eligible"]]
    feature_a = eligible.loc[
        eligible["feature_group"] == "demographic_socioeconomic_lifestyle",
        "feature",
    ].tolist()
    clinical = eligible.loc[
        eligible["feature_group"] == "non_glycemic_clinical",
        "feature",
    ].tolist()
    primary_b = feature_a + clinical
    restricted_b = feature_a + [
        feature for feature in clinical if feature not in flagged_features
    ]

    if not feature_a:
        raise ValueError("No eligible Feature Set A variables were found.")
    if not set(feature_a).issubset(primary_b):
        raise AssertionError("Primary Feature Set B must retain every eligible A feature.")
    if not set(feature_a).issubset(restricted_b):
        raise AssertionError("Restricted Feature Set B must retain every eligible A feature.")
    if set(restricted_b).intersection(flagged_features):
        raise AssertionError("Restricted Feature Set B contains a review-flagged feature.")

    return {
        "A": feature_a,
        "B": primary_b,
        "B-Restricted": restricted_b,
    }


def choose_model_features(
    candidates: list[str],
    ranking: pd.DataFrame,
) -> tuple[list[str], bool]:
    """Apply the existing importance threshold, with its documented fallback."""
    selected = set(ranking.loc[ranking["selected"], "feature"].tolist())
    used_fallback = not selected
    if used_fallback:
        selected = set(candidates)
    return [feature for feature in candidates if feature in selected], used_fallback


def load_review_flagged_features(
    path: Path,
    training_eligibility: pd.DataFrame,
) -> tuple[pd.DataFrame, set[str]]:
    """Read the review list and confirm it matches current training-only flags."""
    if not path.exists():
        raise FileNotFoundError(f"Review-flag file not found: {path}")
    flagged_df = pd.read_csv(path)
    required_columns = {"feature", "review_flag"}
    if not required_columns.issubset(flagged_df.columns):
        raise ValueError(f"{path} must contain columns {sorted(required_columns)}.")

    flagged_df = flagged_df.loc[
        flagged_df["review_flag"].fillna("").astype(str).str.strip().ne("")
    ].copy()
    flagged = flagged_df["feature"].astype(str).tolist()
    if len(flagged) != 12 or len(set(flagged)) != 12:
        raise ValueError(
            f"Expected exactly 12 unique review-flagged variables in {path}; "
            f"found {len(flagged)} rows and {len(set(flagged))} unique variables."
        )

    current_flags = set(
        training_eligibility.loc[
            training_eligibility["review_flag"].fillna("").astype(str).str.strip().ne(""),
            "feature",
        ].astype(str)
    )
    if set(flagged) != current_flags:
        raise ValueError(
            "The review-flag CSV does not match review flags recomputed on the "
            "current training partition."
        )
    return flagged_df.reset_index(drop=True), set(flagged)


def select_features(
    candidates: list[str],
    selection_sample: pd.DataFrame,
    y_sample: pd.Series,
) -> tuple[pd.DataFrame, list[str], bool]:
    """Select features independently using CV permutation importance on training data."""
    ranking = evaluate_cv_permutation_importance(
        lambda X: make_model("random_forest", X),
        selection_sample[candidates],
        y_sample,
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
    )
    selected, used_fallback = choose_model_features(candidates, ranking)
    return ranking, selected, used_fallback


def write_comparison_figure(comparison: pd.DataFrame, output_path: Path) -> None:
    """Save the sole sensitivity-analysis figure: ROC-AUC and PR-AUC comparison."""
    feature_sets = ["A", "B", "B-Restricted"]
    model_families = [
        ("logistic_regression", "Logistic regression", "#4472C4"),
        ("random_forest", "Random forest", "#ED7D31"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)

    for axis, metric, title in zip(
        axes,
        ("roc_auc", "pr_auc"),
        ("ROC-AUC", "PR-AUC"),
    ):
        x = np.arange(len(feature_sets))
        width = 0.34
        for offset, (family, label, color) in enumerate(model_families):
            scores = [
                float(
                    comparison.loc[
                        (comparison["feature_set"] == feature_set)
                        & (comparison["model"] == family),
                        metric,
                    ].iloc[0]
                )
                for feature_set in feature_sets
            ]
            axis.bar(
                x + (offset - 0.5) * width,
                scores,
                width,
                label=label,
                color=color,
            )
        axis.set_title(title)
        axis.set_xticks(x, feature_sets)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Test-set score")
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle("RQ3 sensitivity analysis: test-set discrimination")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_summary(paired: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired ROC-AUC/PR-AUC evidence and overall robustness."""
    primary_contrast = "primary_b_minus_a"
    restricted_contrast = "restricted_b_minus_a"
    restriction_contrast = "restricted_b_minus_primary_b"

    focus = paired.loc[paired["metric"].isin(["roc_auc", "pr_auc"])]
    restricted_positive = (
        focus.loc[focus["contrast"] == restricted_contrast, "ci_lower_95"] > 0
    ).all()
    if bool(restricted_positive) and len(
        focus.loc[focus["contrast"] == restricted_contrast]
    ) == 4:
        overall = (
            "Robust: Restricted B improves ROC-AUC and PR-AUC for both model "
            "families; all paired 95% CIs are above zero."
        )
    elif (
        focus.loc[focus["contrast"] == restricted_contrast, "ci_lower_95"] > 0
    ).any():
        overall = (
            "Partially robust: at least one Restricted B ROC-AUC/PR-AUC gain "
            "has a paired 95% CI above zero, but not all four do."
        )
    else:
        overall = (
            "Not established: no Restricted B ROC-AUC/PR-AUC gain has a paired "
            "95% CI entirely above zero."
        )

    rows: list[dict[str, object]] = []
    for family in ("logistic_regression", "random_forest"):
        for metric in ("roc_auc", "pr_auc"):
            subset = paired.loc[
                (paired["model"] == family) & (paired["metric"] == metric)
            ].set_index("contrast")
            primary = subset.loc[primary_contrast]
            restricted = subset.loc[restricted_contrast]
            effect_of_exclusion = subset.loc[restriction_contrast]
            if restricted["ci_lower_95"] > 0:
                status = "improvement_supported"
            elif restricted["ci_upper_95"] < 0:
                status = "decline_supported"
            else:
                status = "inconclusive"
            rows.append({
                "model": family,
                "metric": metric,
                "primary_b_minus_a": primary["difference"],
                "primary_ci_lower_95": primary["ci_lower_95"],
                "primary_ci_upper_95": primary["ci_upper_95"],
                "restricted_b_minus_a": restricted["difference"],
                "restricted_ci_lower_95": restricted["ci_lower_95"],
                "restricted_ci_upper_95": restricted["ci_upper_95"],
                "restricted_b_minus_primary_b": effect_of_exclusion["difference"],
                "restriction_ci_lower_95": effect_of_exclusion["ci_lower_95"],
                "restriction_ci_upper_95": effect_of_exclusion["ci_upper_95"],
                "restricted_gain_interpretation": status,
                "rq3_robustness_conclusion": overall,
            })
    return pd.DataFrame(rows)


def run_sensitivity_analysis() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the full sensitivity analysis and persist all requested outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_csv(DATA_PATH)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    labelled = df.loc[df[TARGET].notna()].copy()
    y = labelled[TARGET].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError(f"{TARGET} must contain both binary classes 0 and 1.")

    train_df, holdout_df = train_test_split(
        labelled,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    validation_df, test_df = train_test_split(
        holdout_df,
        test_size=0.50,
        stratify=holdout_df[TARGET],
        random_state=RANDOM_STATE,
    )
    del validation_df

    eligibility = feature_eligibility(train_df, TARGET)
    flagged_df, flagged_features = load_review_flagged_features(
        REVIEW_FLAGS_PATH, eligibility
    )
    feature_sets = build_feature_sets(eligibility, flagged_features)

    sample_size = min(FEATURE_SELECTION_SAMPLE_SIZE, len(train_df))
    if sample_size < len(train_df):
        selection_sample, _ = train_test_split(
            train_df,
            train_size=sample_size,
            stratify=train_df[TARGET].astype(int),
            random_state=RANDOM_STATE,
        )
        selection_sample = selection_sample.copy()
    else:
        selection_sample = train_df.copy()
    y_sample = selection_sample[TARGET].astype(int)

    selection_results: dict[str, dict[str, object]] = {}
    required_base = set(feature_sets["A"])
    for feature_set, candidates in feature_sets.items():
        ranking, selected, used_fallback = select_features(
            candidates,
            selection_sample,
            y_sample,
        )
        selection_results[feature_set] = {
            "ranking": ranking,
            "selected": selected,
            "used_fallback": used_fallback,
        }

    feature_rows: list[dict[str, object]] = []
    for feature_set, candidates in feature_sets.items():
        result = selection_results[feature_set]
        ranking = result["ranking"].set_index("feature")
        selected_model_features = set(result["selected"])
        for feature in candidates:
            rank_row = ranking.loc[feature]
            feature_rows.append({
                "feature_set": feature_set,
                "feature": feature,
                "feature_group": eligibility.set_index("feature").loc[
                    feature, "feature_group"
                ],
                "eligible_training_only": True,
                "review_flagged": feature in flagged_features,
                "candidate_feature_count": len(candidates),
                "permutation_importance_mean": rank_row[
                    "permutation_importance_mean"
                ],
                "permutation_importance_std": rank_row[
                    "permutation_importance_std"
                ],
                "stability_score": rank_row["stability_score"],
                "selected_by_cv": bool(rank_row["selected"]),
                "part_of_feature_a_core": (
                    feature_set != "A" and feature in required_base
                ),
                "included_in_model": feature in selected_model_features,
                "selection_fallback_used": bool(result["used_fallback"]),
            })
    feature_set_df = pd.DataFrame(feature_rows)
    feature_set_df.to_csv(OUTPUT_DIR / "sensitivity_feature_sets.csv", index=False)

    eligibility_by_feature = eligibility.set_index("feature")
    flagged_output = flagged_df.copy()
    flagged_output["feature_group"] = flagged_output["feature"].map(
        eligibility_by_feature["feature_group"]
    )
    flagged_output["eligible_in_training"] = flagged_output["feature"].map(
        eligibility_by_feature["eligible"]
    )
    flagged_output["included_in_primary_b_candidates"] = flagged_output[
        "feature"
    ].isin(feature_sets["B"])
    flagged_output["excluded_from_restricted_b_candidates"] = (
        flagged_output["feature"].isin(feature_sets["B"])
        & ~flagged_output["feature"].isin(feature_sets["B-Restricted"])
    )
    flagged_output.to_csv(
        OUTPUT_DIR / "sensitivity_flagged_features.csv", index=False
    )

    model_specs = (
        ("LR-A", "logistic_regression", "A"),
        ("RF-A", "random_forest", "A"),
        ("LR-B", "logistic_regression", "B"),
        ("RF-B", "random_forest", "B"),
        ("LR-B-Restricted", "logistic_regression", "B-Restricted"),
        ("RF-B-Restricted", "random_forest", "B-Restricted"),
    )
    fitted: dict[str, tuple[object, list[str]]] = {}
    comparison_rows: list[dict[str, object]] = []
    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)
    for model_name, model_family, feature_set in model_specs:
        features = list(selection_results[feature_set]["selected"])
        model = make_model(model_family, train_df[features])
        model.fit(train_df[features], y_train)
        fitted[model_name] = (model, features)
        metrics = evaluate_model(model, test_df[features], y_test)
        comparison_rows.append({
            "model_name": model_name,
            "model": model_family,
            "feature_set": feature_set,
            "candidate_feature_count": len(feature_sets[feature_set]),
            "selected_feature_count": len(features),
            **metrics,
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(
        OUTPUT_DIR / "sensitivity_model_comparison.csv", index=False
    )

    contrast_specs = (
        ("primary_b_minus_a", "A", "B"),
        ("restricted_b_minus_a", "A", "B-Restricted"),
        ("restricted_b_minus_primary_b", "B", "B-Restricted"),
    )
    paired_rows: list[dict[str, object]] = []
    model_names = {
        "logistic_regression": {
            "A": "LR-A",
            "B": "LR-B",
            "B-Restricted": "LR-B-Restricted",
        },
        "random_forest": {
            "A": "RF-A",
            "B": "RF-B",
            "B-Restricted": "RF-B-Restricted",
        },
    }
    for family, sets in model_names.items():
        for contrast, reference_set, comparison_set in contrast_specs:
            reference_name = sets[reference_set]
            comparison_name = sets[comparison_set]
            reference_model, reference_features = fitted[reference_name]
            comparison_model, comparison_features = fitted[comparison_name]
            differences = paired_bootstrap_diff_ci(
                reference_model,
                test_df[reference_features],
                comparison_model,
                test_df[comparison_features],
                y_test,
                metrics=METRICS,
                n_bootstrap=N_BOOTSTRAP,
                random_state=RANDOM_STATE,
            )
            for result in differences:
                paired_rows.append({
                    "model": family,
                    "contrast": contrast,
                    "reference_model": reference_name,
                    "comparison_model": comparison_name,
                    "metric": result["metric"],
                    "score_reference": result["score_set_A"],
                    "score_comparison": result["score_set_B"],
                    "difference": result["diff_B_minus_A"],
                    "ci_lower_95": result["ci_lower_95"],
                    "ci_upper_95": result["ci_upper_95"],
                    "ci_excludes_zero": result["ci_excludes_zero"],
                    "bootstrap_repetitions": N_BOOTSTRAP,
                })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(
        OUTPUT_DIR / "sensitivity_paired_bootstrap.csv", index=False
    )

    summary_df = make_summary(paired_df)
    summary_df.to_csv(OUTPUT_DIR / "sensitivity_summary.csv", index=False)
    write_comparison_figure(
        comparison_df,
        OUTPUT_DIR / "sensitivity_model_comparison.png",
    )

    print(f"Training/validation/test sizes: {len(train_df)}/{len(holdout_df) // 2}/{len(test_df)}")
    print("Candidate feature counts:", {
        name: len(features) for name, features in feature_sets.items()
    })
    print("Model feature counts:", {
        row["model_name"]: row["selected_feature_count"]
        for row in comparison_rows
    })
    print(f"Excluded review-flagged features ({len(flagged_features)}):")
    for feature in sorted(flagged_features):
        print(f"  {feature}")
    print("\nTest-set model comparison:")
    print(comparison_df.to_string(index=False))
    print("\nPaired bootstrap ROC-AUC/PR-AUC differences:")
    print(
        paired_df.loc[paired_df["metric"].isin(["roc_auc", "pr_auc"])].to_string(
            index=False
        )
    )
    print("\nRQ3 sensitivity summary:")
    print(summary_df.to_string(index=False))
    print(f"\nOutputs saved under: {OUTPUT_DIR}")
    return comparison_df, paired_df, summary_df


if __name__ == "__main__":
    run_sensitivity_analysis()
