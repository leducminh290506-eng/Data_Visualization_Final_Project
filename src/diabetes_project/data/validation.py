"""Data validation, quality reporting, and feature eligibility pipeline.

Enforces strict leakage prevention:
- Excludes identifiers
- Excludes constant/near-constant columns
- Excludes columns with excessive missingness (>40%)
- Excludes all glycemic biomarkers (glucose, HbA1c) from primary predictive models
- Excludes post-diagnosis treatments and potential target proxies (insulin, diabetes meds)
"""
from collections.abc import Iterable
import numpy as np
import pandas as pd

LEAKAGE_TERMS = (
    "diabetes", "diabetic", "metformin", "insulin", "sulfonylurea", "sglt2", "glp1",
    "dpp4", "glucose", "hba1c", "c_peptide", "hyperglycemia", "hypoglycemia", "prediabetes",
    "risk_score", "overall_health_score", "quality_of_life_score", "complication",
    "self_management", "continuous_glucose",
)


def target_summary(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Compute target value counts and percentages."""
    return (
        df[target].value_counts(dropna=False)
        .rename_axis(target)
        .reset_index(name="count")
        .assign(percentage=lambda x: x["count"] / len(df) * 100)
    )


def build_quality_report(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Build column-by-column data quality report."""
    rows = []
    total_len = len(df)
    for column in df.columns:
        series = df[column]
        n_unique = int(series.nunique(dropna=True))
        missing_count = int(series.isna().sum())
        missing_pct = float(missing_count / total_len * 100)
        is_constant = bool(series.nunique(dropna=False) <= 1)
        is_id = bool(
            n_unique >= max(100, int(total_len * 0.95))
            and not pd.api.types.is_numeric_dtype(series)
        ) or column.lower().endswith(("_id", "id"))

        rows.append({
            "feature": column,
            "dtype": str(series.dtype),
            "n_unique": n_unique,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "is_constant": is_constant,
            "is_identifier_like": is_id,
            "target_column": column == target,
        })
    return pd.DataFrame(rows)


def infer_group(feature: str) -> str:
    """Categorize eligible features into Group A (Demographic/Lifestyle) or Group B (Clinical)."""
    name = feature.lower()
    clinical_terms = (
        "height", "weight", "bmi", "waist", "hip", "body_fat", "lean_body",
        "blood_pressure", "systolic", "diastolic", "pulse_pressure", "heart_rate",
        "cholesterol", "ldl", "hdl", "triglyceride", "creatinine", "bun", "egfr",
        "albumin", "proteinuria", "kidney", "alt_", "ast_", "alp_", "bilirubin",
        "hemoglobin", "hematocrit", "rbc_", "wbc_", "platelet", "mcv_", "mch_",
        "sodium", "potassium", "chloride", "calcium", "magnesium", "uric_acid",
        "iron_", "ferritin", "fatty_liver", "cardiovascular", "hypertension",
        "body_surface_area", "mean_arterial_pressure", "total_protein", "ggt",
        "resting_metabolic_rate", "vitamin", "pulse",
    )
    if any(term in name for term in clinical_terms):
        return "non_glycemic_clinical"
    return "demographic_socioeconomic_lifestyle"


def feature_eligibility(
    df: pd.DataFrame,
    target: str,
    max_missing_pct: float = 40.0,
) -> pd.DataFrame:
    """Determine feature eligibility with transparent exclusion reasons."""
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
            reasons.append("post-diagnosis, glycemic biomarker, or target-proxy concern")

        rows.append({
            **row,
            "eligible": not reasons,
            "exclusion_reason": "; ".join(reasons),
            "feature_group": infer_group(feature),
        })
    return pd.DataFrame(rows)
