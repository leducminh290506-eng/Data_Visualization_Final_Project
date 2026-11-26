from __future__ import annotations

import pandas as pd

from run_sensitivity_analysis import build_feature_sets, choose_model_features


def test_feature_sets_preserve_group_a_and_exclude_review_flags():
    eligibility = pd.DataFrame({
        "feature": ["age", "bmi", "kidney_disease", "systolic_bp"],
        "eligible": [True, True, True, True],
        "feature_group": [
            "demographic_socioeconomic_lifestyle",
            "demographic_socioeconomic_lifestyle",
            "non_glycemic_clinical",
            "non_glycemic_clinical",
        ],
    })

    feature_sets = build_feature_sets(eligibility, {"kidney_disease"})

    assert feature_sets["A"] == ["age", "bmi"]
    assert feature_sets["B"] == ["age", "bmi", "kidney_disease", "systolic_bp"]
    assert feature_sets["B-Restricted"] == ["age", "bmi", "systolic_bp"]
    assert set(feature_sets["A"]).issubset(feature_sets["B-Restricted"])


def test_model_feature_selection_uses_its_own_cv_ranking():
    candidates = ["age", "bmi", "systolic_bp"]
    ranking = pd.DataFrame({
        "feature": candidates,
        "selected": [False, True, True],
    })

    selected, fallback = choose_model_features(candidates, ranking)

    assert selected == ["bmi", "systolic_bp"]
    assert fallback is False
