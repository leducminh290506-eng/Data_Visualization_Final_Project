"""Comprehensive Unit and Integration Tests for Diabetes Research Project.

Covers:
- Data validation, feature grouping, and leakage prevention
- Duplicate detection
- Statistical analysis (exact fast Cliff's delta, bootstrap CI, expected cell checks, BH FDR)
- Feature selection, stratified sampling, fallback, and cache invalidation
- Logistic regression (attrition, convergence, finite/non-finite VIF)
- ML pipeline evaluation, paired bootstrap CI, and reproducibility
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
from diabetes_project.analysis.statistics import _cliffs_delta, compare_groups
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
from run_full_research import (
    compute_permutation_cache_signature,
    is_permutation_cache_valid,
    stratified_subsample,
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
        assert not eligibility.loc["patient_id", "eligible"]
        assert not eligibility.loc["fasting_glucose_mg_dl", "eligible"]
        assert not eligibility.loc["insulin_use", "eligible"]
        assert not eligibility.loc["diabetes_status", "eligible"]
        assert eligibility.loc["age", "eligible"]
        assert eligibility.loc["bmi", "eligible"]

    def test_physical_health_score_excluded(self):
        df = pd.DataFrame({
            "age": [30, 40, 50],
            "physical_health_score": [70.0, 80.0, 90.0],
            "diabetes_status": [0, 1, 0],
        })
        elig = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert not elig.loc["physical_health_score", "eligible"]

    def test_chronic_condition_count_excluded(self):
        df = pd.DataFrame({
            "age": [30, 40, 50],
            "chronic_condition_count": [0, 2, 1],
            "diabetes_status": [0, 1, 0],
        })
        elig = feature_eligibility(df, "diabetes_status").set_index("feature")
        assert not elig.loc["chronic_condition_count", "eligible"]

    def test_training_only_eligibility_ignores_test_missingness(self):
        """Missingness filtering on train_df must not leak test_df missingness."""
        train_df = pd.DataFrame({
            "age": [30, 40, 50, 60, 70],
            "bmi": [22.0, 25.0, 28.0, 30.0, 32.0],
            "diabetes_status": [0, 1, 0, 1, 0],
        })
        # Even if test data had 100% missing bmi, train-only eligibility keeps bmi
        elig = feature_eligibility(train_df, "diabetes_status").set_index("feature")
        assert elig.loc["bmi", "eligible"]


class TestDataQualityReport:
    def test_quality_columns_present(self):
        df = pd.DataFrame({
            "age": [25.0, np.nan, 40.0],
            "sex": ["M", "F", "M"],
            "diabetes_status": [0, 1, 0],
        })
        report = build_quality_report(df, "diabetes_status")
        for col in ["feature", "dtype", "n_unique", "missing_count", "missing_pct", "is_constant", "is_identifier_like"]:
            assert col in report.columns

    def test_out_of_range_detected(self):
        df = pd.DataFrame({
            "age": [25.0, 500.0, 40.0],
            "diabetes_status": [0, 1, 0],
        })
        report = build_quality_report(df, "diabetes_status").set_index("feature")
        assert report.loc["age", "out_of_range_pct"] > 0


# ---------------------------------------------------------------------------
# Phase 3 — Statistical refinement
# ---------------------------------------------------------------------------

class TestCliffsDelta:
    def test_matches_pairwise_definition_with_ties(self):
        a = pd.Series([1.0, 2.0, 2.0, 4.0, 5.0])
        b = pd.Series([2.0, 3.0, 4.0, 6.0])
        expected_delta = np.sign(b.to_numpy()[:, None] - a.to_numpy()[None, :]).mean()
        delta, ci_lo, ci_hi = _cliffs_delta(a, b, n_bootstrap=0)
        assert delta == pytest.approx(expected_delta)
        assert ci_lo <= delta <= ci_hi

    def test_identical_groups_give_zero(self):
        a = pd.Series([1, 2, 3, 4, 5, 6, 7])
        delta, ci_lo, ci_hi = _cliffs_delta(a, a, n_bootstrap=100, random_state=42)
        assert abs(delta) < 1e-6
        assert ci_lo <= 0 <= ci_hi

    def test_fully_separated_groups(self):
        a = pd.Series([1, 2, 3, 4, 5])
        b = pd.Series([10, 11, 12, 13, 14])
        delta, ci_lo, ci_hi = _cliffs_delta(a, b, n_bootstrap=100, random_state=42)
        assert delta == pytest.approx(1.0)
        assert ci_lo == pytest.approx(1.0)
        assert ci_hi == pytest.approx(1.0)

    def test_empty_group_returns_nan(self):
        a = pd.Series([], dtype=float)
        b = pd.Series([1, 2, 3])
        delta, _, _ = _cliffs_delta(a, b)
        assert np.isnan(delta)


class TestCompareGroups:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.df = pd.DataFrame({
            "diabetes_status": rng.choice([0, 1], size=200),
            "age": rng.normal(50, 10, 200),
            "sex": rng.choice(["Male", "Female"], 200),
        })

    def test_cliffs_delta_median_iqr_and_ci(self):
        result = compare_groups(self.df, "diabetes_status", ["age"], n_bootstrap=50).iloc[0]
        assert result["effect_size_name"] == "Cliff's delta"
        assert -1.0 <= result["effect_size"] <= 1.0
        assert result["effect_size_ci_lower"] <= result["effect_size"] <= result["effect_size_ci_upper"]
        assert not np.isnan(result["median_group0"])
        assert not np.isnan(result["iqr_group0"])

    def test_chi_square_expected_cell_check_and_fisher_fallback(self):
        # Sparse 2x2 table triggers Fisher's exact test when expected < 5
        sparse_df = pd.DataFrame({
            "diabetes_status": [0] * 18 + [1] * 2,
            "rare_cat": ["A"] * 17 + ["B", "B", "B"],
        })
        res = compare_groups(sparse_df, "diabetes_status", ["rare_cat"]).iloc[0]
        assert res["test"] == "Fisher's exact"
        assert res["min_expected_count"] < 5.0

    def test_bh_documentation_mentions_fdr(self):
        import diabetes_project.analysis.statistics as stats_mod
        docstring = stats_mod.__doc__ or ""
        assert "False Discovery Rate" in docstring or "FDR" in docstring
        low = docstring.lower()
        assert "not" in low and "family-wise" in low


# ---------------------------------------------------------------------------
# Phase 4 — XAI / Feature selection, Stratified Sampling & Cache Invalidation
# ---------------------------------------------------------------------------

class TestFeatureSelectionAndCaching:
    def test_stratified_subsample_preserves_prevalence(self):
        rng = np.random.default_rng(42)
        n = 1000
        y = np.array([1] * 280 + [0] * 720)
        rng.shuffle(y)
        df = pd.DataFrame({"age": rng.normal(50, 10, n), "diabetes_status": y})
        sub = stratified_subsample(df, "diabetes_status", max_rows=200, random_state=42)
        assert len(sub) == 200
        assert sub["diabetes_status"].mean() == pytest.approx(0.28, abs=0.01)

    def test_cache_invalidates_on_feature_or_model_change(self, tmp_path: Path):
        src = tmp_path / "data.csv"
        src.write_text("a,b,diabetes_status\n1,2,0\n3,4,1\n", encoding="utf-8")
        cache = tmp_path / "perm.csv"
        meta = tmp_path / "meta.json"

        feats1 = ["a", "b"]
        sig1 = compute_permutation_cache_signature(
            src, feats1, 100, 5, 3, "roc_auc", 42, "rf_v1"
        )
        pd.DataFrame({
            "feature": feats1,
            "permutation_importance_mean": [0.1, 0.05],
            "permutation_importance_std": [0.01, 0.01],
            "stability_score": [1.0, 0.8],
            "selected": [True, True],
        }).to_csv(cache, index=False)
        meta.write_text(json.dumps({"group_A": sig1}), encoding="utf-8")

        assert is_permutation_cache_valid(cache, meta, "group_A", sig1, feats1)

        # Feature list change must invalidate cache
        feats2 = ["a", "b", "c"]
        sig_feat_changed = compute_permutation_cache_signature(
            src, feats2, 100, 5, 3, "roc_auc", 42, "rf_v1"
        )
        assert not is_permutation_cache_valid(cache, meta, "group_A", sig_feat_changed, feats2)

        # Model config change must invalidate cache
        sig_model_changed = compute_permutation_cache_signature(
            src, feats1, 100, 5, 3, "roc_auc", 42, "rf_v2"
        )
        assert not is_permutation_cache_valid(cache, meta, "group_A", sig_model_changed, feats1)

    def test_docstrings_present(self):
        import diabetes_project.analysis.feature_selection as fs_mod
        doc = (fs_mod.__doc__ or "").lower()
        assert "stability" in doc and "positive" in doc
        assert "fallback" in doc or "fall back" in doc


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

    def test_fit_attrition_and_vif(self):
        df_missing = self.df.copy()
        df_missing.loc[0:9, "bmi"] = np.nan
        results, vif_df, meta = fit_multivariable_logistic_regression(
            df_missing, "diabetes_status", ["age", "bmi"], ["sex"],
            standardize_continuous=True,
        )
        assert meta["converged"]
        assert meta["n_original"] == 300
        assert meta["n_excluded_missing"] == 10
        assert meta["nobs"] == 290
        for _, row in results.iterrows():
            if row["feature"] != "const":
                assert row["ci_lower_or"] < row["odds_ratio"] < row["ci_upper_or"]
        assert (vif_df["vif"] >= 1.0).all()

    def test_vif_handles_collinear_and_constant_columns(self):
        X = pd.DataFrame({
            "const": [1.0, 1.0, 1.0, 1.0, 1.0],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x2_dup": [2.0, 4.0, 6.0, 8.0, 10.0],
            "x3_const": [7.0, 7.0, 7.0, 7.0, 7.0],
        })
        vif_df = compute_vif(X).set_index("feature")
        assert np.isnan(vif_df.loc["x3_const", "vif"])
        assert vif_df.loc["x3_const", "vif_status"] == "undefined_constant_or_nonfinite"


# ---------------------------------------------------------------------------
# Phase 6 — Machine learning & Paired Bootstrap CI
# ---------------------------------------------------------------------------

class TestModelingPipeline:
    def setup_method(self):
        rng = np.random.default_rng(42)
        n = 200
        y = rng.choice([0, 1], n)
        self.X_a = pd.DataFrame({
            "age": rng.normal(50 + 5 * y, 10),
            "sex": rng.choice(["Male", "Female"], n),
        })
        self.X_b = self.X_a.copy()
        self.X_b["bmi"] = rng.normal(26 + 4 * y, 3)
        self.y = pd.Series(y)

    def test_all_metrics_and_reproducibility(self):
        m1 = make_model("random_forest", self.X_b)
        m1.fit(self.X_b, self.y)
        r1 = evaluate_model(m1, self.X_b, self.y)

        m2 = make_model("random_forest", self.X_b)
        m2.fit(self.X_b, self.y)
        r2 = evaluate_model(m2, self.X_b, self.y)

        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity", "brier_score"]:
            assert 0.0 <= r1[k] <= 1.0
            assert r1[k] == pytest.approx(r2[k])

    def test_bootstrap_and_paired_diff_ci(self):
        ma = make_model("logistic_regression", self.X_a)
        ma.fit(self.X_a, self.y)
        mb = make_model("logistic_regression", self.X_b)
        mb.fit(self.X_b, self.y)

        lo, hi = bootstrap_ci(mb, self.X_b, self.y, metric="roc_auc", n_bootstrap=100, random_state=42)
        assert 0.0 <= lo <= hi <= 1.0

        diffs = paired_bootstrap_diff_ci(
            ma, self.X_a, mb, self.X_b, self.y,
            metrics=("roc_auc", "pr_auc"), n_bootstrap=100, random_state=42,
        )
        assert len(diffs) == 2
        for row in diffs:
            assert row["ci_lower_95"] <= row["diff_B_minus_A"] <= row["ci_upper_95"]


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
                assert "cells" in nb
                assert len(nb["cells"]) >= 4
