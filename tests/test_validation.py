import pandas as pd

from diabetes_project.data.validation import feature_eligibility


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
