"""Data validation, quality reporting, and feature eligibility pipeline.

Design principles
-----------------
* Descriptive data quality reporting (``build_quality_report``) can be run on
  the full dataset for audit transparency.
* Predictive feature eligibility filtering (``feature_eligibility``) uses
  data-dependent statistics (missingness, constant check, cardinality-based
  identifier detection) and MUST therefore be evaluated on **training data
  only** before feature selection and modeling.
* Feature grouping strictly follows the research proposal:
  - Feature Set A (``demographic_socioeconomic_lifestyle``):
    Demographic, socioeconomic, geographic/environmental, and lifestyle/
    behavioural variables only.
  - Feature Set B (``non_glycemic_clinical`` + Feature Set A):
    Superset adding eligible non-glycemic clinical indicators.
  - Any unrecognized variable is assigned ``unclassified_review`` and flagged
    for manual review rather than silently falling back to Group A.

Leakage & ambiguity investigation notes
---------------------------------------
* ``chronic_condition_count``: Empirically verified deterministic target proxy
  (exact algebraic sum of 7 binary comorbidities + ``diabetes_status``, R²=1.0
  across all 97,980 labelled observations). Excluded as leakage.
* ``physical_health_score``: Composite post-diagnosis health score with direct
  negative penalty for ``diabetes_status`` (r = -0.578, R² = 0.93 with
  ``overall_health_score``). Excluded as target-proxy leakage.
* ``obesity_diagnosis``, ``hyperlipidemia``, ``liver_disease``: Legitimate
  non-glycemic clinical indicators (Group B only).
* ``coronary_artery_disease``, ``stroke_history``, ``kidney_disease``:
  Non-glycemic clinical comorbidities (Group B only), explicitly flagged for
  review because they may partially reflect downstream macro/microvascular
  sequelae of longstanding diabetes.
* ``statin_use``, ``blood_pressure_medication``, ``medication_adherence_percent``,
  ``hospitalization_history``, ``emergency_visit_history``,
  ``nutritionist_visits_per_year``, ``annual_checkup``, ``doctor_visit_frequency``:
  Non-glycemic clinical treatment or healthcare-utilization variables (Group B
  only, never Group A), explicitly flagged for review due to potential
  post-diagnosis management or confounding by indication.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Leakage term list
# ---------------------------------------------------------------------------

LEAKAGE_TERMS: tuple[str, ...] = (
    # Target itself and string variants / family diabetes history (conservative)
    "diabetes", "diabetic",
    # Direct glycemic biomarkers and post-diagnosis glycemic monitoring/meds
    "metformin", "insulin", "sulfonylurea", "sglt2", "glp1",
    "dpp4", "glucose", "hba1c", "c_peptide",
    "hyperglycemia", "hypoglycemia", "prediabetes",
    "continuous_glucose",
    # Composite disease risk scores & post-diagnosis composite health scores
    "risk_score", "overall_health_score", "quality_of_life_score",
    "physical_health_score", "self_management",
    # Complication flags (downstream of diagnosis)
    "complication",
    # Deterministic target-sum aggregate: sum(7 conditions) + diabetes_status
    "chronic_condition_count",
)

# ---------------------------------------------------------------------------
# Explicit Feature Set A & Non-glycemic Clinical definitions
# ---------------------------------------------------------------------------

DEMOGRAPHIC_SOCIOECONOMIC_LIFESTYLE_FEATURES: frozenset[str] = frozenset({
    # Demographic & socioeconomic
    "age", "age_group", "sex", "gender", "ethnicity", "race_group",
    "marital_status", "education_level", "employment_status",
    "occupation_category", "income_level", "annual_income",
    "household_size", "dependents", "residential_area_type", "urban_rural",
    "insurance_status",
    # Healthcare access & neighborhood / environmental / geography
    "healthcare_access_score", "healthcare_access",
    "distance_to_healthcare_km", "neighborhood_income_level",
    "food_access_score", "air_quality_index", "environmental_risk_score",
    "walkability_score", "green_space_access", "public_transport_access",
    "community_health_resources", "country", "region", "state_province",
    "city_category", "climate_zone", "urbanization_level",
    # Smoking & alcohol behaviours
    "smoking_status", "smoking_frequency", "cigarettes_per_day", "years_smoked",
    "alcohol_use", "alcohol_frequency", "alcohol_units_per_week",
    # Physical activity, sedentary behaviour, sleep, stress, wellbeing
    "physical_activity_level", "exercise_days_per_week",
    "exercise_minutes_per_week", "sedentary_hours_per_day", "daily_steps",
    "sleep_hours", "sleep_quality", "stress_level", "screen_time_hours",
    "mental_wellbeing_score",
    # Dietary & nutritional behaviour
    "diet_quality_score", "daily_calorie_intake", "carbohydrate_percent",
    "protein_percent", "fat_percent", "sugar_grams_per_day",
    "added_sugar_grams_per_day", "fiber_grams_per_day", "sodium_mg_per_day",
    "fruit_servings_per_day", "vegetable_servings_per_day",
    "whole_grain_servings_per_day", "processed_food_frequency",
    "fast_food_frequency", "sugary_drink_frequency", "breakfast_frequency",
    "meal_frequency", "diet_pattern",
})

NON_GLYCEMIC_CLINICAL_FEATURES: frozenset[str] = frozenset({
    # Anthropometrics & body composition
    "height_cm", "weight_kg", "bmi", "bmi_category",
    "waist_circumference_cm", "hip_circumference_cm", "waist_to_hip_ratio",
    "body_fat_percentage", "lean_body_mass_kg", "body_surface_area",
    "resting_metabolic_rate",
    # Vitals
    "systolic_bp", "diastolic_bp", "pulse_pressure", "mean_arterial_pressure",
    "heart_rate", "resting_heart_rate", "hypertension_status",
    # Lipid panel
    "total_cholesterol_mg_dl", "ldl_mg_dl", "hdl_mg_dl",
    "triglycerides_mg_dl", "vldl_mg_dl", "cholesterol_hdl_ratio",
    "non_hdl_cholesterol",
    # Renal & hepatic labs
    "creatinine_mg_dl", "bun_mg_dl", "egfr_ml_min_1_73m2",
    "urine_albumin_mg_g", "urine_albumin_creatinine_ratio",
    "proteinuria_status", "kidney_disease_status",
    "alt_u_l", "ast_u_l", "alp_u_l", "bilirubin_mg_dl",
    "albumin_g_dl", "total_protein_g_dl", "ggt_u_l", "fatty_liver_status",
    # Hematology, electrolytes & micronutrients
    "hemoglobin_g_dl", "hematocrit_percent", "rbc_count", "wbc_count",
    "platelet_count", "mcv_fl", "mch_pg", "mchc_g_dl",
    "neutrophil_percent", "lymphocyte_percent",
    "sodium_mmol_l", "potassium_mmol_l", "chloride_mmol_l",
    "calcium_mg_dl", "magnesium_mg_dl", "vitamin_d_ng_ml",
    "vitamin_b12_pg_ml", "folate_ng_ml", "uric_acid_mg_dl",
    "iron_ug_dl", "ferritin_ng_ml",
    # Clinical family history (non-diabetes)
    "family_history_cardiovascular_disease",
    "family_history_hypertension",
    "family_history_obesity",
    # Clinical diagnoses & comorbidities (non-glycemic)
    "hypertension", "hyperlipidemia", "cardiovascular_disease",
    "coronary_artery_disease", "stroke_history", "kidney_disease",
    "liver_disease", "thyroid_disorder", "pcos_status", "sleep_apnea",
    "obesity_diagnosis", "metabolic_syndrome",
    # Reproductive clinical history
    "pregnancy_status", "number_of_pregnancies",
    "menopause_status", "age_at_menopause",
    # Non-diabetes pharmacological treatments & clinical care utilization
    "blood_pressure_medication", "statin_use", "medication_adherence_percent",
    "annual_checkup", "doctor_visit_frequency", "nutritionist_visits_per_year",
    "hospitalization_history", "emergency_visit_history",
    # Composite clinical / health scores & chronic aggregate (leakage-excluded)
    "cardiovascular_risk_score", "metabolic_risk_score",
    "obesity_risk_score", "hypertension_risk_score", "kidney_risk_score",
    "overall_health_score", "physical_health_score",
    "quality_of_life_score", "chronic_condition_count",
})

# Ambiguous clinical variables flagged explicitly for domain review
REVIEW_FLAGGED_FEATURES: dict[str, str] = {
    "coronary_artery_disease": (
        "review: clinical comorbidity (possible macrovascular sequela)"
    ),
    "stroke_history": (
        "review: clinical comorbidity (possible macrovascular sequela)"
    ),
    "kidney_disease": (
        "review: clinical comorbidity (possible microvascular sequela)"
    ),
    "kidney_disease_status": (
        "review: clinical comorbidity (possible microvascular sequela)"
    ),
    "statin_use": (
        "review: pharmacological treatment (potential post-diagnosis / confounding by indication)"
    ),
    "blood_pressure_medication": (
        "review: pharmacological treatment (potential confounding by indication)"
    ),
    "medication_adherence_percent": (
        "review: treatment adherence (applies primarily to medicated patients)"
    ),
    "nutritionist_visits_per_year": (
        "review: clinical care utilization (may reflect post-diagnosis counselling)"
    ),
    "hospitalization_history": (
        "review: clinical care utilization (may reflect downstream events)"
    ),
    "emergency_visit_history": (
        "review: clinical care utilization (may reflect downstream events)"
    ),
    "annual_checkup": (
        "review: clinical care utilization (screening/surveillance indicator)"
    ),
    "doctor_visit_frequency": (
        "review: clinical care utilization (surveillance/management indicator)"
    ),
}

# ---------------------------------------------------------------------------
# Semantic range validators (for data-quality flagging, not hard exclusion)
# ---------------------------------------------------------------------------

RANGE_CHECKS: dict[str, tuple[float, float]] = {
    "age": (0.0, 120.0),
    "bmi": (10.0, 80.0),
    "systolic_bp": (50.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "heart_rate": (20.0, 300.0),
    "resting_heart_rate": (20.0, 300.0),
    "sleep_hours": (0.0, 24.0),
    "sedentary_hours_per_day": (0.0, 24.0),
    "total_cholesterol_mg_dl": (50.0, 700.0),
    "hdl_mg_dl": (10.0, 200.0),
    "ldl_mg_dl": (20.0, 500.0),
    "triglycerides_mg_dl": (20.0, 3000.0),
    "egfr_ml_min_1_73m2": (1.0, 200.0),
    "uric_acid_mg_dl": (1.0, 30.0),
    "alt_u_l": (1.0, 5000.0),
}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def target_summary(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Compute target value counts and percentages."""
    return (
        df[target].value_counts(dropna=False)
        .rename_axis(target)
        .reset_index(name="count")
        .assign(percentage=lambda x: x["count"] / len(df) * 100)
    )


def build_quality_report(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Build column-by-column data quality report.

    Includes out-of-range proportions for columns with known semantic bounds.
    """
    rows = []
    total_len = len(df)
    for column in df.columns:
        series = df[column]
        n_unique = int(series.nunique(dropna=True))
        missing_count = int(series.isna().sum())
        missing_pct = float(missing_count / total_len * 100) if total_len else 0.0
        is_constant = bool(series.nunique(dropna=False) <= 1)
        is_id = bool(
            n_unique >= max(100, int(total_len * 0.95))
            and not pd.api.types.is_numeric_dtype(series)
        ) or column.lower().endswith(("_id", "id"))

        out_of_range_pct: float = np.nan
        if column in RANGE_CHECKS and pd.api.types.is_numeric_dtype(series):
            lo, hi = RANGE_CHECKS[column]
            n_valid = series.dropna()
            if len(n_valid) > 0:
                out_of_range_pct = float(((n_valid < lo) | (n_valid > hi)).mean() * 100)

        rows.append({
            "feature": column,
            "dtype": str(series.dtype),
            "n_unique": n_unique,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "out_of_range_pct": out_of_range_pct,
            "is_constant": is_constant,
            "is_identifier_like": is_id,
            "target_column": column == target,
        })
    return pd.DataFrame(rows)


def check_duplicates(df: pd.DataFrame) -> dict[str, float | int]:
    """Return counts and rate of exact duplicate rows."""
    n_dupes = int(df.duplicated().sum())
    return {
        "n_exact_duplicates": n_dupes,
        "n_rows_total": len(df),
        "duplicate_rate_pct": round(n_dupes / max(len(df), 1) * 100, 4),
    }


def infer_group(feature: str) -> str:
    """Categorize a feature into Group A, Non-glycemic Clinical, or Review.

    Returns
    -------
    ``'demographic_socioeconomic_lifestyle'``
        Explicitly vetted Group A features (demographic, socioeconomic,
        geographic/environmental, lifestyle/behavioural).
    ``'non_glycemic_clinical'``
        Non-glycemic clinical indicators (Group B additions, plus excluded
        glycemic/post-diagnosis clinical variables).
    ``'unclassified_review'``
        Any unrecognized feature not matching explicit domain lists; never
        silently defaulted into Group A.
    """
    name = feature.lower()
    if name in DEMOGRAPHIC_SOCIOECONOMIC_LIFESTYLE_FEATURES:
        return "demographic_socioeconomic_lifestyle"
    if name in NON_GLYCEMIC_CLINICAL_FEATURES:
        return "non_glycemic_clinical"

    # Pattern fallback for glycemic/post-diagnosis clinical columns and clinical units
    clinical_suffixes = (
        "_mg_dl", "_mmol_l", "_ng_ml", "_pg_ml", "_ug_dl", "_u_l", "_g_dl",
        "_mg_g", "_fl", "_pg", "_uiu_ml", "_bp",
    )
    clinical_terms = (
        "height", "weight", "bmi", "waist", "hip", "body_fat", "lean_body",
        "blood_pressure", "systolic", "diastolic", "pulse_pressure", "heart_rate",
        "cholesterol", "ldl", "hdl", "triglyceride", "creatinine", "bun", "egfr",
        "albumin", "proteinuria", "kidney", "bilirubin", "hemoglobin",
        "hematocrit", "rbc_", "wbc_", "platelet", "mcv_", "mch", "neutrophil",
        "lymphocyte", "potassium", "chloride", "calcium", "magnesium", "uric_acid",
        "ferritin", "fatty_liver", "cardiovascular", "hypertension",
        "hyperlipidemia", "coronary", "stroke", "liver_disease", "thyroid",
        "pcos", "sleep_apnea", "obesity_diagnosis", "metabolic_syndrome",
        "statin", "medication", "glucose", "hba1c", "insulin", "c_peptide",
        "metformin", "sulfonylurea", "sglt2", "glp1", "dpp4", "diabetic",
        "diabetes", "prediabetes", "hyperglycemia", "hypoglycemia",
        "hospitalization", "emergency_visit", "complication", "risk_score",
        "physical_health_score", "overall_health_score", "quality_of_life_score",
        "chronic_condition", "pregnancy", "menopause",
    )
    if name.endswith(clinical_suffixes) or any(term in name for term in clinical_terms):
        return "non_glycemic_clinical"

    # Unrecognized features must be reviewed rather than silently placed in Group A
    return "unclassified_review"


def feature_eligibility(
    df: pd.DataFrame,
    target: str,
    max_missing_pct: float = 40.0,
) -> pd.DataFrame:
    """Determine feature eligibility with transparent exclusion and review flags.

    For predictive modelling, pass the **training partition** only so that
    data-dependent checks (``is_constant``, ``missing_pct > max_missing_pct``,
    and cardinality-based ``is_identifier_like``) do not inspect validation or
    test rows.
    """
    quality = build_quality_report(df, target)
    rows = []
    for row in quality.to_dict("records"):
        feature = row["feature"]
        reasons: list[str] = []
        lowered = feature.lower()

        if feature == target:
            reasons.append("target")
        if row["is_identifier_like"]:
            reasons.append("identifier-like")
        if row["is_constant"]:
            reasons.append("constant")
        if row["missing_pct"] > max_missing_pct:
            reasons.append(f"missingness>{max_missing_pct:g}%")
        if any(term in lowered for term in LEAKAGE_TERMS):
            reasons.append(
                "leakage: post-diagnosis, glycemic biomarker, or target-proxy"
            )

        group = infer_group(feature)
        review_flag = REVIEW_FLAGGED_FEATURES.get(lowered, "")
        if group == "unclassified_review" and not reasons:
            review_flag = "review: unclassified feature — verify Group A vs Group B assignment"

        rows.append({
            **row,
            "eligible": not reasons,
            "exclusion_reason": "; ".join(reasons),
            "feature_group": group,
            "review_flag": review_flag,
        })
    return pd.DataFrame(rows)
