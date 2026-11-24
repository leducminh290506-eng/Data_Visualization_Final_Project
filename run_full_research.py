"""Master Execution Script for Diabetes Research Project.

Executes all research phases end-to-end:
1. Data Understanding & Quality Validation
2. Feature Eligibility & Leakage Filtering
3. Statistical Hypothesis Testing (RQ1)
4. Multivariable Logistic Regression Inference (RQ2)
5. Explainable AI Feature Selection & Cross-Validation Stability Analysis
6. Machine Learning Model Training & Evaluation (RQ3)
7. Generation of All 300 DPI Publication-Quality Figures
"""
import sys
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
    compute_shap_explanations, evaluate_cv_permutation_importance,
)
from diabetes_project.analysis.logistic_analysis import (
    fit_multivariable_logistic_regression,
)
from diabetes_project.analysis.statistics import compare_groups
from diabetes_project.data.load_data import load_csv
from diabetes_project.data.validation import (
    build_quality_report, feature_eligibility, target_summary,
)
from diabetes_project.modeling.pipeline import evaluate_model, make_model
from diabetes_project.visualization.plots import (
    plot_clinical_group_comparisons, plot_confusion_matrices,
    plot_correlation_heatmap, plot_feature_stability, plot_missing_values,
    plot_model_comparison_bars, plot_odds_ratios_forest,
    plot_permutation_importance, plot_pr_curves, plot_roc_curves,
    plot_shap_summary, plot_target_distribution,
)


def main() -> None:
    print("=" * 70)
    print("STARTING COMPLETE DIABETES RESEARCH EXECUTION PIPELINE")
    print("=" * 70)

    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. DATA UNDERSTANDING & QUALITY VALIDATION
    # -------------------------------------------------------------
    print("\n[Phase 1] Loading and validating dataset...")
    df = load_csv(DATA_PATH)
    total_raw = len(df)
    target = TARGET
    df[target] = pd.to_numeric(df[target], errors="coerce")

    quality_df = build_quality_report(df, target)
    target_sum_df = target_summary(df, target)
    eligibility_df = feature_eligibility(df, target)

    quality_df.to_csv(REPORT_TABLES / "data_quality.csv", index=False)
    target_sum_df.to_csv(REPORT_TABLES / "target_summary.csv", index=False)
    eligibility_df.to_csv(REPORT_TABLES / "feature_eligibility.csv", index=False)
    pd.DataFrame({"column": df.columns}).to_csv(REPORT_TABLES / "data_dictionary_columns.csv", index=False)

    # Plot Target Distribution and Missing Values
    plot_target_distribution(df, target, REPORT_FIGURES / "01_target_distribution.png")
    plot_missing_values(quality_df, REPORT_FIGURES / "02_missing_values.png")

    # Filter out missing targets for supervised analyses
    labelled = df[df[target].notna()].copy()
    y = labelled[target].astype(int)
    print(f"Total rows: {total_raw:,} | Excluded missing target: {total_raw - len(labelled):,} | Usable: {len(labelled):,}")

    # -------------------------------------------------------------
    # 2. FEATURE ELIGIBILITY & GROUPING
    # -------------------------------------------------------------
    print("\n[Phase 2] Filtering candidate features by eligibility...")
    eligible_all = eligibility_df.query("eligible == True")["feature"].tolist()
    group_a_features = eligibility_df.query(
        "eligible == True and feature_group == 'demographic_socioeconomic_lifestyle'"
    )["feature"].tolist()
    group_b_features = eligible_all[:]

    print(f"Eligible features: {len(eligible_all)} (Group A: {len(group_a_features)}, Group B: {len(group_b_features)})")

    # -------------------------------------------------------------
    # 3. STATISTICAL HYPOTHESIS TESTING (RQ1)
    # -------------------------------------------------------------
    print("\n[Phase 3] Performing statistical hypothesis testing (Mann-Whitney U, Chi-square, FDR)...")
    comparisons = compare_groups(labelled, target, eligible_all)
    comparisons.to_csv(REPORT_TABLES / "group_comparisons.csv", index=False)

    # Correlation Heatmap & Group Comparisons Plots
    key_corr_cols = [
        "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate",
        "total_cholesterol_mg_dl", "triglycerides_mg_dl", "hdl_mg_dl",
        "alt_u_l", "egfr_ml_min_1_73m2", "sleep_hours", "sedentary_hours_per_day",
    ]
    avail_corr_cols = [c for c in key_corr_cols if c in labelled.columns]
    plot_correlation_heatmap(labelled, avail_corr_cols, REPORT_FIGURES / "03_correlation_heatmap.png")

    key_comp_cols = ["age", "bmi", "systolic_bp", "triglycerides_mg_dl"]
    avail_comp_cols = [c for c in key_comp_cols if c in labelled.columns]
    plot_clinical_group_comparisons(labelled, target, avail_comp_cols, REPORT_FIGURES / "04_group_comparisons_clinical.png")

    # -------------------------------------------------------------
    # 4. STRATIFIED TRAIN / VALIDATION / TEST SPLIT (70 / 15 / 15)
    # -------------------------------------------------------------
    print("\n[Phase 4] Creating Stratified Train (70%) / Validation (15%) / Test (15%) splits...")
    train_df, holdout_df = train_test_split(
        labelled, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    valid_df, test_df = train_test_split(
        holdout_df, test_size=0.50, stratify=holdout_df[target], random_state=RANDOM_STATE
    )

    pd.DataFrame({
        "split": ["train", "validation", "test"],
        "sample_size": [len(train_df), len(valid_df), len(test_df)],
        "diabetes_prevalence": [train_df[target].mean(), valid_df[target].mean(), test_df[target].mean()],
    }).to_csv(REPORT_TABLES / "data_splits.csv", index=False)

    # -------------------------------------------------------------
    # 5. MULTIVARIABLE LOGISTIC REGRESSION INFERENCE (RQ2)
    # -------------------------------------------------------------
    print("\n[Phase 5] Fitting Multivariable Logistic Regression using Statsmodels (RQ2)...")
    logit_cont = [
        c for c in [
            "age", "annual_income", "sedentary_hours_per_day", "sleep_hours",
            "bmi", "systolic_bp", "diastolic_bp", "resting_heart_rate",
            "total_cholesterol_mg_dl", "hdl_mg_dl", "triglycerides_mg_dl",
            "egfr_ml_min_1_73m2", "alt_u_l", "uric_acid_mg_dl",
        ] if c in train_df.columns
    ]
    logit_cat = [
        c for c in ["sex", "education_level", "smoking_status", "physical_activity_level"]
        if c in train_df.columns
    ]

    logit_results, vif_df, logit_meta = fit_multivariable_logistic_regression(
        train_df, target, logit_cont, logit_cat, standardize_continuous=True
    )
    logit_results.to_csv(REPORT_TABLES / "logistic_regression_inference.csv", index=False)
    vif_df.to_csv(REPORT_TABLES / "vif_analysis.csv", index=False)
    plot_odds_ratios_forest(logit_results, REPORT_FIGURES / "08_odds_ratio_forest_plot.png")
    print(f"Logit model converged: {logit_meta['converged']} | Pseudo R2: {logit_meta['prsquared']:.4f} | N: {logit_meta['nobs']:,}")

    # -------------------------------------------------------------
    # 6. EXPLAINABLE AI FEATURE SELECTION & STABILITY (Phase 3)
    # -------------------------------------------------------------
    print("\n[Phase 6] Running Permutation Feature Importance & Stability Analysis...")
    # Use stratified subsample for computationally demanding permutation importance
    selection_sample = train_df.sample(min(8000, len(train_df)), random_state=RANDOM_STATE)
    y_sample = selection_sample[target].astype(int)

    # Check if permutation tables exist to save time
    perm_a_file = REPORT_TABLES / "permutation_importance_group_A.csv"
    perm_b_file = REPORT_TABLES / "permutation_importance_group_B.csv"

    if perm_a_file.exists() and perm_b_file.exists():
        print("  Loading existing permutation rankings from reports/tables/...")
        ranking_a = pd.read_csv(perm_a_file)
        ranking_b = pd.read_csv(perm_b_file)
    else:
        # Feature Set A Permutation & Stability
        ranking_a = evaluate_cv_permutation_importance(
            lambda X: make_model("random_forest", X),
            selection_sample[group_a_features],
            y_sample,
            n_splits=5,
            scoring="roc_auc",
            random_state=RANDOM_STATE,
        )
        ranking_a.to_csv(perm_a_file, index=False)

        # Feature Set B Permutation & Stability
        ranking_b = evaluate_cv_permutation_importance(
            lambda X: make_model("random_forest", X),
            selection_sample[group_b_features],
            y_sample,
            n_splits=5,
            scoring="roc_auc",
            random_state=RANDOM_STATE,
        )
        ranking_b.to_csv(perm_b_file, index=False)
        ranking_b.to_csv(REPORT_TABLES / "feature_stability_cv.csv", index=False)

    plot_permutation_importance(ranking_a, ranking_b, REPORT_FIGURES / "05_permutation_importance_rankings.png")
    plot_feature_stability(ranking_b, REPORT_FIGURES / "06_feature_stability_cv.png")

    selected_a = ranking_a.query("selected == True")["feature"].tolist() or group_a_features[:20]
    selected_b = ranking_b.query("selected == True")["feature"].tolist() or group_b_features[:25]
    print(f"Selected features - Group A: {len(selected_a)}, Group B: {len(selected_b)}")

    # -------------------------------------------------------------
    # 7. SHAP EXPLAINABILITY ANALYSIS
    # -------------------------------------------------------------
    print("\n[Phase 7] Computing SHAP TreeExplainer on Random Forest...")
    rf_b_model = make_model("random_forest", train_df[selected_b])
    rf_b_model.fit(train_df[selected_b], train_df[target].astype(int))

    shap_sample = train_df[selected_b].sample(min(300, len(train_df)), random_state=RANDOM_STATE)
    shap_vals, X_trans_df, feat_names = compute_shap_explanations(rf_b_model, shap_sample, max_samples=300)
    plot_shap_summary(shap_vals, X_trans_df, REPORT_FIGURES / "07_shap_summary_beeswarm.png")

    # -------------------------------------------------------------
    # 8. MACHINE LEARNING TRAINING & EVALUATION (RQ3)
    # -------------------------------------------------------------
    print("\n[Phase 8] Training and evaluating the 4 primary model combinations...")
    models_config = {
        "LR-A": ("logistic_regression", selected_a),
        "RF-A": ("random_forest", selected_a),
        "LR-B": ("logistic_regression", selected_b),
        "RF-B": ("random_forest", selected_b),
    }

    fitted_models = {}
    val_metrics_list = []
    test_metrics_list = []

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
            "model_name": name, "model": m_type, "feature_group": name[-1],
            "selected_feature_count": len(feats), **val_m,
        })

        test_m = evaluate_model(model, test_df[feats], y_test)
        test_metrics_list.append({
            "model_name": name, "model": m_type, "feature_group": name[-1],
            "selected_feature_count": len(feats), **test_m,
        })

    val_res_df = pd.DataFrame(val_metrics_list)
    test_res_df = pd.DataFrame(test_metrics_list)
    val_res_df.to_csv(REPORT_TABLES / "model_comparison_validation.csv", index=False)
    test_res_df.to_csv(REPORT_TABLES / "model_comparison_test.csv", index=False)

    # -------------------------------------------------------------
    # 9. FINAL VISUALIZATIONS (RQ3)
    # -------------------------------------------------------------
    print("\n[Phase 9] Generating evaluation figures (ROC, PR, Confusion Matrices, Comparison Bar)...")
    plot_roc_curves(fitted_models, test_df, y_test, REPORT_FIGURES / "09_roc_curves_comparison.png")
    plot_pr_curves(fitted_models, test_df, y_test, REPORT_FIGURES / "10_pr_curves_comparison.png")
    plot_confusion_matrices(fitted_models, test_df, y_test, REPORT_FIGURES / "11_confusion_matrices.png")
    plot_model_comparison_bars(test_res_df, REPORT_FIGURES / "12_model_performance_comparison.png")

    print("\n" + "=" * 70)
    print("ALL ANALYSES AND VISUALIZATIONS SUCCESSFULLY COMPLETED!")
    print(f"Tables saved to: {REPORT_TABLES}")
    print(f"Figures saved to: {REPORT_FIGURES}")
    print("=" * 70)


if __name__ == "__main__":
    main()
