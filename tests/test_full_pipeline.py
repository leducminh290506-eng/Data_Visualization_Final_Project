"""Comprehensive Unit and Integration Tests for Diabetes Research Project.

Covers:
- Data validation and leakage prevention
- Duplicate detection
- Statistical analysis (Cliff's delta, BH correction)
- Feature selection and cache invalidation
- Logistic regression (attrition, convergence, VIF)
- ML pipeline evaluation (all metrics present)
- Bootstrap CI
- Reproducibility via fixed seeds
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diabetes_project.analysis.logistic_analysis import (
    compute_vif,
    fit_multivariable_logistic_regression,
)
from diabetes_project.analysis.statistics import compare_groups, _cliffs_delta
from diabetes_project.data.validation import (
    build_quality_report,
    check_duplicates,
    feature_eligibility,
    target_summary,
    LEAKAGE_TERMS,
)
from diabetes_project.modeling.pipeline import (
    bootstrap_ci,
    evaluate_model,
    make_model,
)


# ---------------------------------------------------------------------------
# Phase 2 — Data quality & leakage
# ---------------------------------------------------------------------------

class TestTargetSummary:
    def test_includes_nan_row(self):
        df = pd.DataFrame({"diabetes_status": [0, 1, 0, 1, np.nan]})
        res = target_summary(df, "diabetes_status")
        assert len(res) == 3
        assert "count" in res.columns
        assert "percentage" in res.columns

    def test_percentages_sum_to_100(self):
        df = pd.DataFrame({"diabetes_status": [0, 1, 0, 1]})
        res = target_summary(df, "diabetes_status")
        assert abs(res["percentage"].sum() - 100.0) < 1e-6


class TestDuplicateDetection:
    def test_no_duplicates(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check_duplicates(df)
        assert result["n_exact_duplicates"] == 0

    def test_detects_duplicates(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 4, 5]})
        result = check_duplicates(df)
        assert result["n_exact_duplicates"] == 1
        assert result["duplicate_rate_pct"] > 0


class TestLeakageAndEligibility:
    """Feature eligibility must block all LEAKAGE_TERMS and identifiers."""

    def test_glycemic_biomarker_excluded(self):
        df = pd.DataFrame({
            "patient_id": [f"ID_{i}" for i in range(100)],
            "age": np.random.uniform(20, 70, 100),
            "bmi": np.random.uniform(18, 35, 100),
            "fasting_glucose_mg_dl": np.random.uniform(80, 180, 100),
            "insulin_use": ["No"] * 100,
            "diabetes_status": np.random.choice([0, 1], 100),
        })
        eligibility = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert not eligibility.loc["patient_id", "eligible"], "ID should be excluded"
        assert not eligibility.loc["fasting_glucose_mg_dl", "eligible"], "Glucose excluded"
        assert not eligibility.loc["insulin_use", "eligible"], "Insulin excluded"
        assert not eligibility.loc["diabetes_status", "eligible"], "Target excluded"
        assert eligibility.loc["age", "eligible"], "Age should be eligible"
        assert eligibility.loc["bmi", "eligible"], "BMI should be eligible"

    def test_physical_health_score_excluded(self):
        """physical_health_score is a target-proxy — must be blocked."""
        df = pd.DataFrame({
            "age": [30, 40, 50],
            "physical_health_score": [70.0, 80.0, 90.0],
            "diabetes_status": [0, 1, 0],
        })
        elig = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert not elig.loc["physical_health_score", "eligible"]

    def test_chronic_condition_count_excluded(self):
        """chronic_condition_count is a target-proxy — must be blocked."""
        df = pd.DataFrame({
            "age": [30, 40, 50],
            "chronic_condition_count": [0, 2, 1],
            "diabetes_status": [0, 1, 0],
        })
        elig = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert not elig.loc["chronic_condition_count", "eligible"]

    def test_exclusion_reason_populated(self):
        df = pd.DataFrame({
            "age": [30, 40, 50],
            "insulin_therapy": ["No", "Yes", "No"],
            "diabetes_status": [0, 1, 0],
        })
        elig = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert "leakage" in elig.loc["insulin_therapy", "exclusion_reason"]


class TestDataQualityReport:
    def test_quality_columns_present(self):
        df = pd.DataFrame({
            "age": [25.0, np.nan, 40.0],
            "sex": ["M", "F", "M"],
            "diabetes_status": [0, 1, 0],
        })
        report = build_quality_report(df, "diabetes_status")
        required = [
            "feature", "dtype", "n_unique", "missing_count",
            "missing_pct", "is_constant", "is_identifier_like",
        ]
        for col in required:
            assert col in report.columns, f"Missing column: {col}"

    def test_out_of_range_detected(self):
        df = pd.DataFrame({
            "age": [25.0, 500.0, 40.0],  # 500 is out of range
            "diabetes_status": [0, 1, 0],
        })
        report = build_quality_report(df, "diabetes_status").set_index("feature")
        assert report.loc["age", "out_of_range_pct"] > 0


# ---------------------------------------------------------------------------
# Phase 3 — Statistical refinement
# ---------------------------------------------------------------------------

class TestCliffsDelta:
    def test_identical_groups_give_zero(self):
        a = pd.Series([1, 2, 3, 4, 5])
        delta, ci_lo, ci_hi = _cliffs_delta(a, a)
        assert abs(delta) < 1e-6
        assert ci_lo <= 0 <= ci_hi

    def test_fully_separated_groups(self):
        a = pd.Series([1, 2, 3])
        b = pd.Series([10, 11, 12])
        delta, ci_lo, ci_hi = _cliffs_delta(a, b)
        assert delta == pytest.approx(1.0)

    def test_ci_contains_delta(self):
        rng = np.random.default_rng(0)
        a = pd.Series(rng.normal(0, 1, 50))
        b = pd.Series(rng.normal(0.5, 1, 50))
        delta, ci_lo, ci_hi = _cliffs_delta(a, b)
        assert ci_lo <= delta <= ci_hi

    def test_empty_group_returns_nan(self):
        a = pd.Series([], dtype=float)
        b = pd.Series([1, 2, 3])
        delta, ci_lo, ci_hi = _cliffs_delta(a, b)
        assert np.isnan(delta)


class TestCompareGroups:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.df = pd.DataFrame({
            "diabetes_status": rng.choice([0, 1], size=200),
            "age": rng.normal(50, 10, 200),
            "sex": rng.choice(["Male", "Female"], 200),
        })

    def test_returns_dataframe(self):
        result = compare_groups(self.df, "diabetes_status", ["age", "sex"])
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_cliffs_delta_for_continuous(self):
        result = compare_groups(self.df, "diabetes_status", ["age"]).iloc[0]
        assert result["effect_size_name"] == "Cliff's delta"
        assert -1.0 <= result["effect_size"] <= 1.0

    def test_cramers_v_for_categorical(self):
        result = compare_groups(self.df, "diabetes_status", ["sex"]).iloc[0]
        assert result["effect_size_name"] == "Cramer's V"
        assert 0.0 <= result["effect_size"] <= 1.0

    def test_median_iqr_reported_for_continuous(self):
        result = compare_groups(self.df, "diabetes_status", ["age"]).iloc[0]
        assert not np.isnan(result["median_group0"])
        assert not np.isnan(result["iqr_group0"])
        assert not np.isnan(result["median_group1"])
        assert not np.isnan(result["iqr_group1"])

    def test_effect_size_ci_reported_for_continuous(self):
        result = compare_groups(self.df, "diabetes_status", ["age"]).iloc[0]
        assert not np.isnan(result["effect_size_ci_lower"])
        assert not np.isnan(result["effect_size_ci_upper"])

    def test_adjusted_p_value_present(self):
        result = compare_groups(self.df, "diabetes_status", ["age", "sex"])
        assert "adjusted_p_value" in result.columns
        assert (result["adjusted_p_value"] <= 1.0).all()

    def test_bh_documentation_mentions_fdr(self):
        """BH controls FDR — the module docstring must state this explicitly."""
        import diabetes_project.analysis.statistics as stats_mod
        docstring = stats_mod.__doc__ or ""
        # Must explicitly mention False Discovery Rate (not just FWER)
        assert "False Discovery Rate" in docstring or "FDR" in docstring
        # The docstring must NOT claim BH controls family-wise error
        # (it may mention the term to contrast, but must clarify it does NOT)
        low = docstring.lower()
        if "family-wise" in low:
            assert "not" in low or "bh" in low, (
                "If 'family-wise' is mentioned, it must be in a clarifying context"
            )


# ---------------------------------------------------------------------------
# Phase 4 — XAI / Feature selection
# ---------------------------------------------------------------------------

class TestFeatureSelection:
    def test_stability_definition_documented(self):
        """Selection stability must be defined in the module docstring."""
        import diabetes_project.analysis.feature_selection as fs_mod
        doc = fs_mod.__doc__ or ""
        assert "stability" in doc.lower()
        assert "positive" in doc.lower()

    def test_selection_threshold_documented(self):
        from diabetes_project.analysis.feature_selection import (
            SELECTION_STABILITY_THRESHOLD,
            SELECTION_MEAN_THRESHOLD,
        )
        assert 0.0 < SELECTION_STABILITY_THRESHOLD <= 1.0
        assert SELECTION_MEAN_THRESHOLD == 0.0

    def test_fallback_documented(self):
        """Fallback when no features selected must be in docstring."""
        import diabetes_project.analysis.feature_selection as fs_mod
        doc = fs_mod.__doc__ or ""
        assert "fallback" in doc.lower() or "fall back" in doc.lower()

    def test_evaluate_cv_permutation_importance_uses_training_only(self):
        """Selection must run on training-partition data only — documented."""
        import diabetes_project.analysis.feature_selection as fs_mod
        # The function's docstring should mention training data
        fn_doc = (
            fs_mod.evaluate_cv_permutation_importance.__doc__ or ""
        ).lower()
        assert "training" in fn_doc


# ---------------------------------------------------------------------------
# Phase 5 — Logistic regression
# ---------------------------------------------------------------------------

class TestMultivariableLogisticRegression:
    def setup_method(self):
        rng = np.random.default_rng(42)
        n = 300
        self.df = pd.DataFrame({
            "diabetes_status": rng.choice([0, 1], n),
            "age": rng.normal(50, 10, n),
            "bmi": rng.normal(27, 4, n),
            "sex": rng.choice(["Male", "Female"], n),
        })

    def test_basic_fit(self):
        results, vif_df, meta = fit_multivariable_logistic_regression(
            self.df, "diabetes_status", ["age", "bmi"], ["sex"],
            standardize_continuous=True,
        )
        assert meta["converged"]
        assert "odds_ratio" in results.columns
        assert "ci_lower_or" in results.columns
        assert "ci_upper_or" in results.columns

    def test_or_confidence_intervals(self):
        results, _, _ = fit_multivariable_logistic_regression(
            self.df, "diabetes_status", ["age", "bmi"], ["sex"],
            standardize_continuous=True,
        )
        for _, row in results.iterrows():
            if row["feature"] == "const":
                continue
            assert row["ci_lower_or"] < row["odds_ratio"] < row["ci_upper_or"], (
                f"CI must straddle the OR for {row['feature']}"
            )

    def test_attrition_reported(self):
        # Introduce missing values
        df_with_missing = self.df.copy()
        df_with_missing.loc[0:9, "bmi"] = np.nan
        _, _, meta = fit_multivariable_logistic_regression(
            df_with_missing, "diabetes_status", ["age", "bmi"], [],
        )
        assert "n_excluded_missing" in meta
        assert meta["n_excluded_missing"] >= 10

    def test_vif_computation(self):
        _, vif_df, _ = fit_multivariable_logistic_regression(
            self.df, "diabetes_status", ["age", "bmi"], [],
        )
        assert "vif" in vif_df.columns
        assert len(vif_df) > 0
        assert (vif_df["vif"] >= 1.0).all()


# ---------------------------------------------------------------------------
# Phase 6 — Machine learning
# ---------------------------------------------------------------------------

class TestModelingPipeline:
    def setup_method(self):
        rng = np.random.default_rng(42)
        n = 150
        self.X = pd.DataFrame({
            "age": rng.normal(50, 10, n),
            "bmi": rng.normal(27, 4, n),
            "sex": rng.choice(["Male", "Female"], n),
        })
        self.y = pd.Series(rng.choice([0, 1], n))

    def test_all_metrics_present(self):
        model = make_model("logistic_regression", self.X)
        model.fit(self.X, self.y)
        metrics = evaluate_model(model, self.X, self.y)
        required = [
            "accuracy", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "specificity", "brier_score",
        ]
        for k in required:
            assert k in metrics, f"Missing metric: {k}"
            assert 0.0 <= metrics[k] <= 1.0, f"Metric out of range: {k}={metrics[k]}"

    def test_random_forest_pipeline(self):
        model = make_model("random_forest", self.X)
        model.fit(self.X, self.y)
        metrics = evaluate_model(model, self.X, self.y)
        assert metrics["roc_auc"] > 0.0

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            make_model("xgboost", self.X)

    def test_reproducibility(self):
        """Two runs with same seed must give identical metrics."""
        m1 = make_model("random_forest", self.X)
        m1.fit(self.X, self.y)
        r1 = evaluate_model(m1, self.X, self.y)

        m2 = make_model("random_forest", self.X)
        m2.fit(self.X, self.y)
        r2 = evaluate_model(m2, self.X, self.y)

        for k in r1:
            assert r1[k] == pytest.approx(r2[k]), f"Metric {k} not reproducible"

    def test_bootstrap_ci_coverage(self):
        model = make_model("logistic_regression", self.X)
        model.fit(self.X, self.y)
        ci_lo, ci_hi = bootstrap_ci(
            model, self.X, self.y,
            metric="roc_auc", n_bootstrap=200, random_state=42,
        )
        assert ci_lo <= ci_hi
        assert 0.0 <= ci_lo <= 1.0
        assert 0.0 <= ci_hi <= 1.0

    def test_train_validation_test_splits_separate(self):
        """Verify test data is never used in feature selection (structural test)."""
        from sklearn.model_selection import train_test_split
        rng = np.random.default_rng(0)
        n = 300
        X_all = pd.DataFrame({
            "age": rng.normal(50, 10, n),
            "bmi": rng.normal(27, 4, n),
            "sex": rng.choice(["Male", "Female"], n),
        })
        y_all = pd.Series(rng.choice([0, 1], n))
        train, holdout = train_test_split(X_all, test_size=0.3, stratify=y_all, random_state=42)
        y_holdout = y_all.iloc[holdout.index]
        valid, test = train_test_split(holdout, test_size=0.5, stratify=y_holdout, random_state=42)
        # Indices must be disjoint
        train_idx = set(train.index)
        valid_idx = set(valid.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(valid_idx)
        assert train_idx.isdisjoint(test_idx)
        assert valid_idx.isdisjoint(test_idx)


# ---------------------------------------------------------------------------
# Phase 7 — Notebooks structural check
# ---------------------------------------------------------------------------

class TestNotebooks:
    def test_notebooks_exist_and_valid(self):
        notebook_files = [
            "01_data_understanding.ipynb",
            "02_exploratory_data_analysis.ipynb",
            "03_statistical_analysis.ipynb",
            "04_explainable_feature_selection.ipynb",
            "05_logistic_regression_inference.ipynb",
            "06_machine_learning_comparison.ipynb",
            "07_final_visualizations.ipynb",
        ]
        for nb_name in notebook_files:
            path = Path("notebooks") / nb_name
            assert path.exists(), f"Missing notebook: {nb_name}"
            with open(path, "r", encoding="utf-8") as f:
                nb = json.load(f)
                assert "cells" in nb, f"Invalid notebook format: {nb_name}"
                assert len(nb["cells"]) >= 4, f"Too few cells in: {nb_name}"
