"""Data validation, quality reporting, and feature eligibility pipeline.

Design principles
-----------------
* All leakage guards are encoded here and applied *before* any predictive
  modelling step.
* The ``feature_eligibility`` function intentionally accepts the full dataset
  for descriptive quality reporting, but the caller MUST ensure that the
  eligibility decision is used only on training-data-derived columns (i.e.
  columns are selected before the train/test split is done, based on what the
  full data tells us about *column metadata* — not on outcome distributions).
  For label-based filtering (e.g. variance within strata) always use
  training rows only.

Leakage taxonomy
----------------
Post-diagnosis treatments
    insulin, metformin, sulfonylurea, sglt2, glp1, dpp4
Direct glycemic biomarkers (target-generating variables in synthetic cohorts)
    glucose, hba1c, c_peptide, hyperglycemia, hypoglycemia, prediabetes,
    continuous_glucose
Composite health scores (derived from outcome or correlated proxy variables)
    overall_health_score, quality_of_life_score, physical_health_score,
    self_management, risk_score
Complication flags (downstream of diabetes, not upstream predictors)
    complication, diabetic, diabetes (the target itself and string variants)
Chronic condition aggregates (can embed the target indirectly)
    chronic_condition_count
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections.abc import Iterable

# ---------------------------------------------------------------------------
# Leakage term list
# ---------------------------------------------------------------------------

LEAKAGE_TERMS: tuple[str, ...] = (
    # Target itself and string variants
    "diabetes", "diabetic",
    # Glycemic biomarkers
    "metformin", "insulin", "sulfonylurea", "sglt2", "glp1",
    "dpp4", "glucose", "hba1c", "c_peptide",
    "hyperglycemia", "hypoglycemia", "prediabetes",
    "continuous_glucose",
    # Composite proxy scores (derived from outcome or highly correlated proxies)
    "risk_score", "overall_health_score", "quality_of_life_score",
    "physical_health_score", "self_management",
    # Complication flags (downstream of diagnosis)
    "complication",
    # Chronic condition aggregates embed the target indirectly
    "chronic_condition_count",
)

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
        missing_pct = float(missing_count / total_len * 100)
        is_constant = bool(series.nunique(dropna=False) <= 1)
        is_id = bool(
            n_unique >= max(100, int(total_len * 0.95))
            and not pd.api.types.is_numeric_dtype(series)
        ) or column.lower().endswith(("_id", "id"))

        # Semantic range check
        out_of_range_pct: float = np.nan
        if column in RANGE_CHECKS and pd.api.types.is_numeric_dtype(series):
            lo, hi = RANGE_CHECKS[column]
            n_valid = series.dropna()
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


def check_duplicates(df: pd.DataFrame) -> dict[str, int]:
    """Return counts of exact and near-duplicate rows.

    Returns
    -------
    dict with keys:
        ``n_exact_duplicates``  — rows that are 100 % identical.
        ``n_rows_total``        — total rows in the frame.
    """
    n_dupes = int(df.duplicated().sum())
    return {
        "n_exact_duplicates": n_dupes,
        "n_rows_total": len(df),
        "duplicate_rate_pct": round(n_dupes / max(len(df), 1) * 100, 4),
    }


def infer_group(feature: str) -> str:
    """Categorize eligible features into Group A or Group B.

    Group A — Demographic / Socioeconomic / Lifestyle
    Group B (superset) — All eligible, including non-glycemic clinical markers
    """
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
        # Additional clinical comorbidities (non-glycemic)
        "liver_disease", "coronary_artery_disease", "kidney_disease",
        "obesity_diagnosis",
    )
    if any(term in name for term in clinical_terms):
        return "non_glycemic_clinical"
    return "demographic_socioeconomic_lifestyle"


def feature_eligibility(
    df: pd.DataFrame,
    target: str,
    max_missing_pct: float = 40.0,
) -> pd.DataFrame:
    """Determine feature eligibility with transparent exclusion reasons.

    Parameters
    ----------
    df              : Full dataset (used for column-metadata checks only).
    target          : Target column name.
    max_missing_pct : Columns with more missing values than this % are excluded.

    Notes
    -----
    This function examines *column metadata* (dtype, missingness, name) — it
    does not use outcome distributions.  Therefore it is safe to call on the
    full dataset before splitting, because no label-based information leaks
    through column selection.

    Excluded feature categories (with reason codes)
    ------------------------------------------------
    ``target``
        The outcome column itself.
    ``identifier-like``
        High-cardinality string columns or columns ending in ``_id`` / ``id``.
    ``constant``
        Columns with ≤ 1 distinct value (including NaN).
    ``missingness>{pct}%``
        Columns exceeding ``max_missing_pct`` missing observations.
    ``leakage: post-diagnosis / glycemic / target-proxy``
        Columns matching LEAKAGE_TERMS (see module docstring for full list).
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

        rows.append({
            **row,
            "eligible": not reasons,
            "exclusion_reason": "; ".join(reasons),
            "feature_group": infer_group(feature),
        })
    return pd.DataFrame(rows)
