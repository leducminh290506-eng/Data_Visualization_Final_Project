"""Master Execution Script for Diabetes Research Project.

Canonical entry-point to reproduce ALL published results end-to-end.

Execution phases
----------------
1.  Descriptive Data Quality Audit (full dataset metadata & missingness)
2.  Stratified Train / Validation / Test Split (70 / 15 / 15)
3.  Predictive Feature Eligibility & Grouping (strictly on training data)
4.  Statistical Hypothesis Testing (RQ1 — Mann-Whitney + Cliff's delta, Chi-square, BH FDR)
5.  Multivariable Logistic Regression (RQ2 — inferential analysis on training data)
6.  Permutation Importance & CV Stability (XAI feature selection on stratified train sample)
7.  SHAP TreeExplainer (XAI explainability)
8.  Machine Learning Training & Evaluation (RQ3 — LR-A, RF-A, LR-B, RF-B + paired bootstrap CIs)
9.  Publication-quality Figure Generation

Usage
-----
    python run_full_research.py

Cache invalidation
------------------
Permutation importance CSVs in ``reports/tables/`` are paired with a metadata
signature in ``permutation_cache_meta.json``. Cache is invalidated and
recomputed whenever any of the following change:
  - Dataset file size or modification time
  - Exact candidate feature list for Group A or Group B
  - Model configuration / hyperparameters
  - CV splits, repeats, scoring metric, sample size, or random_state
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.config import (
    DATA_PATH, RANDOM_STATE, REPORT_FIGURES, REPORT_TABLES, TARGET,
)
from diabetes_project.analysis.feature_selection import (
    compute_shap_explanations,
    evaluate_cv_permutation_importance,
)
from diabetes_project.analysis.logistic_analysis import (
    fit_multivariable_logistic_regression,
)
from diabetes_project.analysis.statistics import compare_groups
from diabetes_project.data.load_data import load_csv
from diabetes_project.data.validation import (
    build_quality_report,
    check_duplicates,
    feature_eligibility,
    target_summary,
)
from diabetes_project.modeling.pipeline import (
    bootstrap_ci,
    evaluate_model,
    make_model,
    paired_bootstrap_diff_ci,
)
from diabetes_project.visualization.plots import (
    plot_clinical_group_comparisons,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_feature_stability,
    plot_missing_values,
    plot_model_comparison_bars,
    plot_odds_ratios_forest,
    plot_permutation_importance,
    plot_pr_curves,
    plot_roc_curves,
    plot_shap_summary,
    plot_target_distribution,
)


# ---------------------------------------------------------------------------
# Cache & sampling helpers
# ---------------------------------------------------------------------------

def compute_permutation_cache_signature(
    source_path: Path,
    features: list[str],
    sample_size: int,
    n_splits: int,
    n_repeats: int,
    scoring: str,
    random_state: int,
    model_config_str: str,
) -> str:
    """Build a deterministic SHA-256 signature for permutation cache validation."""
    stat = source_path.stat() if source_path.exists() else None
    payload = {
        "source_size": stat.st_size if stat else None,
        "source_mtime_ns": stat.st_mtime_ns if stat else None,
        "features": sorted(features),
        "sample_size": int(sample_size),
        "n_splits": int(n_splits),
        "n_repeats": int(n_repeats),
        "scoring": scoring,
        "random_state": int(random_state),
        "model_config": model_config_str,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def is_permutation_cache_valid(
    cache_path: Path,
    meta_path: Path,
    group_key: str,
    expected_signature: str,
    expected_features: list[str],
) -> bool:
    """Return True iff the cached CSV exists, matches schema, exact features,
    and recorded configuration signature."""
    if not cache_path.exists() or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get(group_key) != expected_signature:
            return False
        cached = pd.read_csv(cache_path)
        required_cols = {
            "feature",
            "permutation_importance_mean",
            "permutation_importance_std",
            "stability_score",
            "selected",
        }
        if not required_cols.issubset(cached.columns):
            return False
        if set(cached["feature"].tolist()) != set(expected_features):
            return False
    except Exception:
        return False
    return True


def stratified_subsample(
    df: pd.DataFrame,
    target: str,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    """Return a truly stratified subsample of up to ``max_rows`` rows."""
    if len(df) <= max_rows:
        return df.copy()
    subsample, _ = train_test_split(
        df,
        train_size=max_rows,
        stratify=df[target].astype(int),
        random_state=random_state,
    )
    return subsample.copy()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("STARTING COMPLETE DIABETES RESEARCH EXECUTION PIPELINE")
    print("=" * 70)

    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. DESCRIPTIVE DATA UNDERSTANDING & QUALITY AUDIT
    # =========================================================================
    print("\n[Phase 1] Loading dataset and running descriptive quality audit...")
    df = load_csv(DATA_PATH)
    total_raw = len(df)
    target = TARGET
    df[target] = pd.to_numeric(df[target], errors="coerce")

    dupe_info = check_duplicates(df)
    print(
        f"  Exact duplicate rows: {dupe_info['n_exact_duplicates']:,} "
        f"({dupe_info['duplicate_rate_pct']:.2f}%)"
    )
    pd.DataFrame([dupe_info]).to_csv(REPORT_TABLES / "duplicate_summary.csv", index=False)

    quality_df = build_quality_report(df, target)
    target_sum_df = target_summary(df, target)

    quality_df.to_csv(REPORT_TABLES / "data_quality.csv", index=False)
    target_sum_df.to_csv(REPORT_TABLES / "target_summary.csv", index=False)
    pd.DataFrame({"column": df.columns}).to_csv(
        REPORT_TABLES / "data_dictionary_columns.csv", index=False
    )

    plot_target_distribution(df, target, REPORT_FIGURES / "01_target_distribution.png")
    plot_missing_values(quality_df, REPORT_FIGURES / "02_missing_values.png")

    labelled = df[df[target].notna()].copy()
    y = labelled[target].astype(int)
    n_missing_target = total_raw - len(labelled)
    print(
        f"  Rows: {total_raw:,} total | "
        f"{n_missing_target:,} excluded (missing target) | "
        f"{len(labelled):,} usable | "
        f"Prevalence: {y.mean() * 100:.1f}%"
    )

    # =========================================================================
    # 2. STRATIFIED TRAIN / VALIDATION / TEST SPLIT  (70 / 15 / 15)
    # =========================================================================
    print("\n[Phase 2] Creating Stratified 70 / 15 / 15 split before predictive filtering...")
    train_df, holdout_df = train_test_split(
        labelled, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    valid_df, test_df = train_test_split(
        holdout_df,
        test_size=0.50,
        stratify=holdout_df[target],
        random_state=RANDOM_STATE,
    )

    split_summary = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "sample_size": [len(train_df), len(valid_df), len(test_df)],
        "diabetes_prevalence": [
            train_df[target].mean(),
            valid_df[target].mean(),
            test_df[target].mean(),
        ],
    })
    split_summary.to_csv(REPORT_TABLES / "data_splits.csv", index=False)
    print(split_summary.to_string(index=False))

    # =========================================================================
    # 3. PREDICTIVE FEATURE ELIGIBILITY & GROUPING (TRAINING DATA ONLY)
    # =========================================================================
    print("\n[Phase 3] Determining predictive feature eligibility on TRAINING data only...")
    eligibility_df = feature_eligibility(train_df, target)
    eligibility_df.to_csv(REPORT_TABLES / "feature_eligibility.csv", index=False)

    excluded_df = eligibility_df[~eligibility_df["eligible"]].copy()
    excluded_df.to_csv(REPORT_TABLES / "feature_exclusions_audit.csv", index=False)

    review_df = eligibility_df[eligibility_df["review_flag"] != ""].copy()
    review_df.to_csv(REPORT_TABLES / "feature_review_flags.csv", index=False)

    # Group A: demographic / socioeconomic / lifestyle only
    group_a_features = eligibility_df.query(
        "eligible == True and feature_group == 'demographic_socioeconomic_lifestyle'"
    )["feature"].tolist()

    # Group B: superset of Group A + eligible non-glycemic clinical features
    group_b_features = eligibility_df.query(
        "eligible == True and feature_group in ('demographic_socioeconomic_lifestyle', 'non_glycemic_clinical')"
    )["feature"].tolist()

    unclassified = eligibility_df.query(
        "eligible == True and feature_group == 'unclassified_review'"
    )["feature"].tolist()

    assert set(group_a_features).issubset(set(group_b_features)), (
        "Invariant violated: Feature Set B must contain Feature Set A."
    )

    print(
        f"  Features (from train_df): {len(train_df.columns):,} total | "
        f"Excluded: {(~eligibility_df['eligible']).sum():,} | "
        f"Group A: {len(group_a_features)} | "
        f"Group B: {len(group_b_features)} | "
        f"Unclassified for review: {len(unclassified)}"
    )

    # =========================================================================
    # 4. STATISTICAL HYPOTHESIS TESTING (RQ1)
    # =========================================================================
    print(
        "\n[Phase 4] Performing statistical hypothesis testing "
        "(Mann-Whitney U -> Cliff's delta + 95% bootstrap CI, Chi-square/Fisher, BH FDR)..."
    )
    comparisons = compare_groups(
        labelled, target, group_b_features, n_bootstrap=200, random_state=RANDOM_STATE
    )
    comparisons.to_csv(REPORT_TABLES / "group_comparisons.csv", index=False)
    print(
        f"  Features tested: {len(comparisons)} | "
        f"BH-significant (adj-p < 0.05): "
        f"{(comparisons['adjusted_p_value'] < 0.05).sum()}"
    )

    key_corr_cols = [
        "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate",
        "total_cholesterol_mg_dl", "triglycerides_mg_dl", "hdl_mg_dl",
        "alt_u_l", "egfr_ml_min_1_73m2", "sleep_hours", "sedentary_hours_per_day",
    ]
    avail_corr_cols = [c for c in key_corr_cols if c in labelled.columns]
    plot_correlation_heatmap(
        labelled, avail_corr_cols, REPORT_FIGURES / "03_correlation_heatmap.png"
    )

    key_comp_cols = ["age", "bmi", "systolic_bp", "triglycerides_mg_dl"]
    avail_comp_cols = [c for c in key_comp_cols if c in labelled.columns]
    plot_clinical_group_comparisons(
        labelled, target, avail_comp_cols,
        REPORT_FIGURES / "04_group_comparisons_clinical.png",
    )

    # =========================================================================
    # 5. MULTIVARIABLE LOGISTIC REGRESSION INFERENCE (RQ2)
    # =========================================================================
    print("\n[Phase 5] Fitting Multivariable Logistic Regression (RQ2, train_df only)...")
    _hr_col = next(
        (c for c in ["resting_heart_rate", "heart_rate"] if c in train_df.columns),
        None,
    )
    logit_cont_candidates = [
        "age", "annual_income", "sedentary_hours_per_day", "sleep_hours",
        "bmi", "systolic_bp", "diastolic_bp",
        _hr_col,
        "total_cholesterol_mg_dl", "hdl_mg_dl", "triglycerides_mg_dl",
        "egfr_ml_min_1_73m2", "alt_u_l", "uric_acid_mg_dl",
    ]
    logit_cont = [c for c in logit_cont_candidates if c and c in train_df.columns]
    logit_cat = [
        c for c in ["sex", "education_level", "smoking_status", "physical_activity_level"]
        if c in train_df.columns
    ]

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        logit_results, vif_df, logit_meta = fit_multivariable_logistic_regression(
            train_df, target, logit_cont, logit_cat, standardize_continuous=True
        )
        for warning in w:
            print(f"  WARNING: {warning.message}")

    logit_results.to_csv(REPORT_TABLES / "logistic_regression_inference.csv", index=False)
    vif_df.to_csv(REPORT_TABLES / "vif_analysis.csv", index=False)
    pd.DataFrame([logit_meta]).to_csv(
        REPORT_TABLES / "logistic_regression_metadata.csv", index=False
    )
    plot_odds_ratios_forest(logit_results, REPORT_FIGURES / "08_odds_ratio_forest_plot.png")
    print(
        f"  Converged: {logit_meta['converged']} | "
        f"N original: {logit_meta['n_original']:,} | "
        f"Excluded (missing): {logit_meta['n_excluded_missing']:,} | "
        f"N analysed: {logit_meta['nobs']:,} | "
        f"McFadden Pseudo-R2: {logit_meta['prsquared']:.4f} | "
        f"Max VIF: {logit_meta['max_vif']:.2f}"
    )

    # =========================================================================
    # 6. EXPLAINABLE AI FEATURE SELECTION & STABILITY (TRAINING DATA ONLY)
    # =========================================================================
    print("\n[Phase 6] Permutation Importance & CV Stability Analysis (stratified train subsample)...")
    sample_n = min(8000, len(train_df))
    selection_sample = stratified_subsample(
        train_df, target, max_rows=sample_n, random_state=RANDOM_STATE
    )
    y_sample = selection_sample[target].astype(int)

    n_splits = 5
    n_repeats = 3
    scoring = "roc_auc"
    model_sig = inspect.getsource(make_model)

    sig_a = compute_permutation_cache_signature(
        DATA_PATH, group_a_features, len(selection_sample),
        n_splits, n_repeats, scoring, RANDOM_STATE, model_sig,
    )
    sig_b = compute_permutation_cache_signature(
        DATA_PATH, group_b_features, len(selection_sample),
        n_splits, n_repeats, scoring, RANDOM_STATE, model_sig,
    )

    perm_a_file = REPORT_TABLES / "permutation_importance_group_A.csv"
    perm_b_file = REPORT_TABLES / "permutation_importance_group_B.csv"
    meta_file = REPORT_TABLES / "permutation_cache_meta.json"

    cache_a_valid = is_permutation_cache_valid(
        perm_a_file, meta_file, "group_A", sig_a, group_a_features
    )
    cache_b_valid = is_permutation_cache_valid(
        perm_b_file, meta_file, "group_B", sig_b, group_b_features
    )

    if cache_a_valid and cache_b_valid:
        print("  Loading validated permutation rankings from reports/tables/...")
        ranking_a = pd.read_csv(perm_a_file)
        ranking_b = pd.read_csv(perm_b_file)
    else:
        print("  Cache missing or invalidated — computing CV permutation importance...")
        ranking_a = evaluate_cv_permutation_importance(
            lambda X: make_model("random_forest", X),
            selection_sample[group_a_features],
            y_sample,
            n_splits=n_splits,
            n_repeats=n_repeats,
            scoring=scoring,
            random_state=RANDOM_STATE,
        )
        ranking_a.to_csv(perm_a_file, index=False)

        ranking_b = evaluate_cv_permutation_importance(
            lambda X: make_model("random_forest", X),
            selection_sample[group_b_features],
            y_sample,
            n_splits=n_splits,
            n_repeats=n_repeats,
            scoring=scoring,
            random_state=RANDOM_STATE,
        )
        ranking_b.to_csv(perm_b_file, index=False)
        ranking_b.to_csv(REPORT_TABLES / "feature_stability_cv.csv", index=False)

        meta_file.write_text(
            json.dumps({"group_A": sig_a, "group_B": sig_b}, indent=2),
            encoding="utf-8",
        )

    plot_permutation_importance(
        ranking_a, ranking_b, REPORT_FIGURES / "05_permutation_importance_rankings.png"
    )
    plot_feature_stability(ranking_b, REPORT_FIGURES / "06_feature_stability_cv.png")

    _selected_a_raw = ranking_a.query("selected == True")["feature"].tolist()
    _selected_b_raw = ranking_b.query("selected == True")["feature"].tolist()

    if not _selected_a_raw:
        warnings.warn(
            "No Group-A features met (mean > 0 and stability >= 0.8); "
            "falling back to all eligible Group-A features.",
            UserWarning, stacklevel=1,
        )
    if not _selected_b_raw:
        warnings.warn(
            "No Group-B features met (mean > 0 and stability >= 0.8); "
            "falling back to all eligible Group-B features.",
            UserWarning, stacklevel=1,
        )

    selected_a: list[str] = [
        f for f in (_selected_a_raw or group_a_features) if f in train_df.columns
    ]
    selected_b: list[str] = [
        f for f in (_selected_b_raw or group_b_features) if f in train_df.columns
    ]

    print(
        f"  Selected features — Group A: {len(selected_a)} "
        f"({'fallback' if not _selected_a_raw else 'threshold-based'}) | "
        f"Group B: {len(selected_b)} "
        f"({'fallback' if not _selected_b_raw else 'threshold-based'})"
    )

    # =========================================================================
    # 7. SHAP EXPLAINABILITY
    # =========================================================================
    print("\n[Phase 7] Computing SHAP TreeExplainer on Random Forest (Group B)...")
    rf_b_model = make_model("random_forest", train_df[selected_b])
    rf_b_model.fit(train_df[selected_b], train_df[target].astype(int))

    shap_sample = stratified_subsample(
        train_df, target, max_rows=300, random_state=RANDOM_STATE
    )[selected_b]
    shap_vals, X_trans_df, _ = compute_shap_explanations(
        rf_b_model, shap_sample, max_samples=300, random_state=RANDOM_STATE
    )
    plot_shap_summary(shap_vals, X_trans_df, REPORT_FIGURES / "07_shap_summary_beeswarm.png")

    # =========================================================================
    # 8. MACHINE LEARNING TRAINING & EVALUATION (RQ3)
    # =========================================================================
    print("\n[Phase 8] Training and evaluating 4 primary model combinations...")
    models_config: dict[str, tuple[str, list[str]]] = {
        "LR-A": ("logistic_regression", selected_a),
        "RF-A": ("random_forest", selected_a),
        "LR-B": ("logistic_regression", selected_b),
        "RF-B": ("random_forest", selected_b),
    }

    fitted_models: dict[str, tuple] = {}
    val_metrics_list: list[dict] = []
    test_metrics_list: list[dict] = []
    bootstrap_rows: list[dict] = []

    y_train = train_df[target].astype(int)
    y_valid = valid_df[target].astype(int)
    y_test = test_df[target].astype(int)

    for name, (m_type, feats) in models_config.items():
        print(f"  Training {name} ({m_type}) with {len(feats)} features...")
        model = make_model(m_type, train_df[feats])
        model.fit(train_df[feats], y_train)
        fitted_models[name] = (model, feats)

        val_m = evaluate_model(model, valid_df[feats], y_valid)
        val_metrics_list.append({
            "model_name": name,
            "model": m_type,
            "feature_group": name[-1],
            "selected_feature_count": len(feats),
            **val_m,
        })

        test_m = evaluate_model(model, test_df[feats], y_test)
        ci_lo, ci_hi = bootstrap_ci(
            model, test_df[feats], y_test,
            metric="roc_auc", n_bootstrap=1000, random_state=RANDOM_STATE,
        )
        pr_lo, pr_hi = bootstrap_ci(
            model, test_df[feats], y_test,
            metric="pr_auc", n_bootstrap=1000, random_state=RANDOM_STATE,
        )
        bootstrap_rows.extend([
            {
                "model_name": name,
                "metric": "roc_auc",
                "point_estimate": test_m["roc_auc"],
                "bootstrap_ci_lower_95": ci_lo,
                "bootstrap_ci_upper_95": ci_hi,
            },
            {
                "model_name": name,
                "metric": "pr_auc",
                "point_estimate": test_m["pr_auc"],
                "bootstrap_ci_lower_95": pr_lo,
                "bootstrap_ci_upper_95": pr_hi,
            },
        ])

        test_metrics_list.append({
            "model_name": name,
            "model": m_type,
            "feature_group": name[-1],
            "selected_feature_count": len(feats),
            **test_m,
        })

    # Paired bootstrap differences between Set A and Set B (test set, untouched)
    paired_diff_rows: list[dict] = []
    for family_label, name_a, name_b in (
        ("Logistic Regression (LR-B - LR-A)", "LR-A", "LR-B"),
        ("Random Forest (RF-B - RF-A)", "RF-A", "RF-B"),
    ):
        model_a, feats_a = fitted_models[name_a]
        model_b, feats_b = fitted_models[name_b]
        diffs = paired_bootstrap_diff_ci(
            model_a, test_df[feats_a],
            model_b, test_df[feats_b],
            y_test,
            metrics=("roc_auc", "pr_auc"),
            n_bootstrap=1000,
            random_state=RANDOM_STATE,
        )
        for row in diffs:
            paired_diff_rows.append({"comparison": family_label, **row})

    val_res_df = pd.DataFrame(val_metrics_list)
    test_res_df = pd.DataFrame(test_metrics_list)
    paired_diff_df = pd.DataFrame(paired_diff_rows)

    val_res_df.to_csv(REPORT_TABLES / "model_comparison_validation.csv", index=False)
    test_res_df.to_csv(REPORT_TABLES / "model_comparison_test.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(
        REPORT_TABLES / "bootstrap_ci_roc_auc.csv", index=False
    )
    paired_diff_df.to_csv(
        REPORT_TABLES / "model_paired_differences_test.csv", index=False
    )

    print("\n  Test-set performance summary:")
    for _, row in test_res_df.iterrows():
        bs_roc = next(
            (r for r in bootstrap_rows if r["model_name"] == row["model_name"] and r["metric"] == "roc_auc"), {}
        )
        print(
            f"    {row['model_name']:5s} | "
            f"ROC-AUC={row['roc_auc']:.4f} "
            f"[{bs_roc.get('bootstrap_ci_lower_95', float('nan')):.4f}-"
            f"{bs_roc.get('bootstrap_ci_upper_95', float('nan')):.4f}] | "
            f"PR-AUC={row['pr_auc']:.4f} | "
            f"F1={row['f1']:.4f} | "
            f"Spec={row['specificity']:.4f} | "
            f"Brier={row['brier_score']:.4f}"
        )
    print("\n  Paired Bootstrap Differences (Set B - Set A):")
    print(paired_diff_df.to_string(index=False))

    # =========================================================================
    # 9. PUBLICATION-QUALITY FIGURES (RQ3)
    # =========================================================================
    print("\n[Phase 9] Generating evaluation figures...")
    plot_roc_curves(
        fitted_models, test_df, y_test, REPORT_FIGURES / "09_roc_curves_comparison.png"
    )
    plot_pr_curves(
        fitted_models, test_df, y_test, REPORT_FIGURES / "10_pr_curves_comparison.png"
    )
    plot_confusion_matrices(
        fitted_models, test_df, y_test, REPORT_FIGURES / "11_confusion_matrices.png"
    )
    plot_model_comparison_bars(test_res_df, REPORT_FIGURES / "12_model_performance_comparison.png")

    print("\n" + "=" * 70)
    print("ALL ANALYSES AND VISUALIZATIONS SUCCESSFULLY COMPLETED!")
    print(f"  Tables  -> {REPORT_TABLES}")
    print(f"  Figures -> {REPORT_FIGURES}")
    print("=" * 70)


if __name__ == "__main__":
    main()
