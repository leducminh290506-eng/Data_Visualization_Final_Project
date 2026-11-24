"""Comprehensive Unit and Integration Tests for Diabetes Research Project."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from diabetes_project.analysis.logistic_analysis import (
    compute_vif, fit_multivariable_logistic_regression,
)
from diabetes_project.data.validation import feature_eligibility, target_summary
from diabetes_project.modeling.pipeline import evaluate_model, make_model


def test_target_summary():
    df = pd.DataFrame({"diabetes_status": [0, 1, 0, 1, np.nan]})
    res = target_summary(df, "diabetes_status")
    assert len(res) == 3
    assert "count" in res.columns
    assert "percentage" in res.columns


def test_leakage_and_eligibility():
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


def test_multivariable_logistic_regression():
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "diabetes_status": np.random.choice([0, 1], n),
        "age": np.random.normal(50, 10, n),
        "bmi": np.random.normal(27, 4, n),
        "sex": np.random.choice(["Male", "Female"], n),
    })
    results, vif_df, meta = fit_multivariable_logistic_regression(
        df, "diabetes_status", ["age", "bmi"], ["sex"], standardize_continuous=True
    )
    assert meta["converged"]
    assert "odds_ratio" in results.columns
    assert "ci_lower_or" in results.columns
    assert "vif" in vif_df.columns
    assert len(vif_df) > 0


def test_modeling_pipeline_evaluation():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame({
        "age": np.random.normal(50, 10, n),
        "sex": np.random.choice(["Male", "Female"], n),
    })
    y = pd.Series(np.random.choice([0, 1], n))

    model = make_model("logistic_regression", X)
    model.fit(X, y)
    metrics = evaluate_model(model, X, y)

    required_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity", "brier_score"]
    for k in required_keys:
        assert k in metrics
        assert 0.0 <= metrics[k] <= 1.0


def test_notebooks_exist_and_valid():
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
