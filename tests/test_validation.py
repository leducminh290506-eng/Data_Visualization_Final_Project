"""Unit tests for data/validation.py."""
import numpy as np
import pandas as pd

from diabetes_project.data.validation import (
    check_duplicates,
    feature_eligibility,
    build_quality_report,
)


def test_feature_eligibility_excludes_target_and_post_diagnosis_columns():
    frame = pd.DataFrame({
        "patient_id": ["a", "b", "c"],
        "age": [20, 40, 60],
        "diabetes_status": [0, 1, 0],
        "diabetes_medication": ["No", "Yes", "No"],
    })
    result = feature_eligibility(frame, "diabetes_status").set_index("feature")
    assert not result.loc["patient_id", "eligible"]
    assert not result.loc["diabetes_status", "eligible"]
    assert not result.loc["diabetes_medication", "eligible"]
    assert result.loc["age", "eligible"]


def test_duplicate_detection_works():
    df = pd.DataFrame({"a": [1, 2, 2], "b": [4, 5, 5]})
    info = check_duplicates(df)
    assert info["n_exact_duplicates"] == 1


def test_quality_report_has_out_of_range_column():
    df = pd.DataFrame({
        "age": [25.0, np.nan, 999.0],
        "diabetes_status": [0, 1, 0],
    })
    report = build_quality_report(df, "diabetes_status")
    assert "out_of_range_pct" in report.columns
