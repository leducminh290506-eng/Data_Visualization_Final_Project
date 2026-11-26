"""Unit tests for data/validation.py and data/load_data.py."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from diabetes_project.data.load_data import load_csv
from diabetes_project.data.validation import (
    build_quality_report,
    check_duplicates,
    feature_eligibility,
    infer_group,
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


def test_feature_grouping_set_a_vs_b_and_unrecognized_review():
    assert infer_group("age") == "demographic_socioeconomic_lifestyle"
    assert infer_group("fast_food_frequency") == "demographic_socioeconomic_lifestyle"
    assert infer_group("breakfast_frequency") == "demographic_socioeconomic_lifestyle"
    assert infer_group("sodium_mg_per_day") == "demographic_socioeconomic_lifestyle"
    assert infer_group("obesity_diagnosis") == "non_glycemic_clinical"
    assert infer_group("coronary_artery_disease") == "non_glycemic_clinical"
    assert infer_group("liver_disease") == "non_glycemic_clinical"
    assert infer_group("hyperlipidemia") == "non_glycemic_clinical"
    assert infer_group("statin_use") == "non_glycemic_clinical"
    assert infer_group("mchc_g_dl") == "non_glycemic_clinical"
    # Unrecognized variables must NOT silently fall into Group A
    assert infer_group("some_unknown_feature_xyz") == "unclassified_review"


def test_ambiguous_features_flagged_and_set_b_superset():
    df = pd.DataFrame({
        "age": [30, 45, 60, 50],
        "bmi": [22.0, 31.0, 29.0, 33.0],
        "obesity_diagnosis": ["No", "Yes", "No", "Yes"],
        "coronary_artery_disease": ["No", "No", "Yes", "No"],
        "statin_use": ["No", "Yes", "Yes", "No"],
        "mystery_col": [1, 2, 3, 4],
        "diabetes_status": [0, 1, 1, 0],
    })
    elig = feature_eligibility(df, "diabetes_status").set_index("feature")
    assert elig.loc["coronary_artery_disease", "review_flag"] != ""
    assert elig.loc["statin_use", "review_flag"] != ""
    assert elig.loc["mystery_col", "feature_group"] == "unclassified_review"
    assert elig.loc["mystery_col", "review_flag"] != ""

    group_a = set(elig.query("eligible == True and feature_group == 'demographic_socioeconomic_lifestyle'").index)
    group_b = set(elig.query("eligible == True and feature_group in ('demographic_socioeconomic_lifestyle', 'non_glycemic_clinical')").index)
    assert group_a.issubset(group_b)
    assert "age" in group_a
    assert "statin_use" not in group_a
    assert "obesity_diagnosis" not in group_a
    assert "mystery_col" not in group_a


def test_load_csv_auto_extracts_from_zip(tmp_path: Path):
    csv_path = tmp_path / "diabetes_large_dataset.csv"
    zip_path = tmp_path / "diabetes_dataset.zip"
    sample_csv = "age,diabetes_status\n45,0\n62,1\n"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("diabetes_large_dataset.csv", sample_csv)

    assert not csv_path.exists()
    loaded = load_csv(csv_path)
    assert csv_path.exists()
    assert loaded.shape == (2, 2)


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
