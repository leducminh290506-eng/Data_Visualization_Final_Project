"""Multivariable Logistic Regression for statistical inference (RQ2).

Purpose
-------
This module fits an *inferential* multivariable logistic regression using
Statsmodels.  The goal is to estimate the **adjusted association** between
each covariate and diabetes status after conditioning on all other covariates
in the model — it does NOT establish causal relationships.

Covariate selection rationale
------------------------------
Continuous covariates were selected a priori based on established
epidemiological literature linking each factor to type-2 diabetes risk:
  age, BMI, blood pressure, lipid panel (cholesterol, HDL, triglycerides),
  renal function (eGFR), liver function (ALT), uric acid, sleep, sedentary
  behaviour, and income as a socioeconomic proxy.

Categorical covariates (sex, education, smoking, physical activity) were
included as known confounders in the relationship between the continuous
predictors and diabetes status.

Standardised Odds Ratios
------------------------
Continuous covariates are standardised (z-scored) before fitting.  Therefore
the Odds Ratios reported for continuous predictors represent the multiplicative
change in odds of diabetes for a **one-standard-deviation increase** in the
covariate — not for a one-unit increase.  This facilitates comparison of
effect magnitudes across covariates measured on different scales.

Interpretation caveat
---------------------
All ORs represent *adjusted statistical associations* conditional on the
other covariates.  Given the cross-sectional, observational (and potentially
synthetic) nature of the data, causal inference is not warranted.

VIF interpretation
------------------
Variance Inflation Factor (VIF) > 10 is a common threshold for severe
multicollinearity.  VIF 5–10 suggests moderate collinearity warranting review.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Calculate Variance Inflation Factor (VIF) for design matrix columns.

    Handles undefined or non-finite VIF values (e.g. from zero-variance or
    perfectly collinear columns) cleanly by coercing non-finite outputs to NaN
    and recording ``vif_status``.
    """
    vif_data = []
    cols = [c for c in X.columns if c != "const"]
    X_numeric = X.astype(float)
    X_values = X_numeric.to_numpy()

    for col in cols:
        col_idx = X_numeric.columns.get_loc(col)
        col_vals = X_values[:, col_idx]
        if not np.all(np.isfinite(col_vals)) or np.nanstd(col_vals) == 0:
            vif_data.append({
                "feature": col,
                "vif": np.nan,
                "vif_status": "undefined_constant_or_nonfinite",
            })
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                val = float(variance_inflation_factor(X_values, col_idx))
            except Exception:
                val = np.nan
        if not np.isfinite(val):
            vif_data.append({
                "feature": col,
                "vif": np.nan,
                "vif_status": "undefined_collinear",
            })
        else:
            vif_data.append({
                "feature": col,
                "vif": val,
                "vif_status": "ok",
            })

    if not vif_data:
        return pd.DataFrame(columns=["feature", "vif", "vif_status"])
    return pd.DataFrame(vif_data).sort_values("vif", ascending=False, na_position="last")


def fit_multivariable_logistic_regression(
    df: pd.DataFrame,
    target: str,
    continuous_features: list[str],
    categorical_features: list[str],
    standardize_continuous: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit multivariable logistic regression using statsmodels.Logit.

    Parameters
    ----------
    df                     : Training partition only — no test-set rows.
    target                 : Binary outcome column (0/1).
    continuous_features    : Continuous covariate names.
    categorical_features   : Categorical covariate names (dummy-coded internally).
    standardize_continuous : If True, z-score continuous covariates before
                             fitting (recommended for standardised ORs).

    Returns
    -------
    results_df : DataFrame — one row per covariate — with columns:
        feature, beta, std_error, z_statistic, p_value,
        odds_ratio, ci_lower_or, ci_upper_or.
    vif_df     : DataFrame with VIF multicollinearity diagnostics.
    metadata   : Dict with nobs, converged, prsquared, aic, bic, llf, llnull,
                 llr_pvalue, n_excluded_missing, n_original.
    """
    all_cols = [target] + continuous_features + categorical_features
    available_cols = [c for c in all_cols if c in df.columns]
    n_original = len(df)
    clean_df = df[available_cols].dropna().copy()
    n_excluded = n_original - len(clean_df)

    if n_excluded > 0:
        warnings.warn(
            f"Logistic regression: {n_excluded:,} of {n_original:,} rows excluded "
            f"due to missing values in covariates or target (complete-case analysis). "
            f"N analysed = {len(clean_df):,}.",
            UserWarning, stacklevel=2,
        )

    y = clean_df[target].astype(int)

    cont_cols = [c for c in continuous_features if c in clean_df.columns]
    X_cont = clean_df[cont_cols].copy()
    if standardize_continuous and cont_cols:
        means = X_cont.mean()
        stds = X_cont.std().replace(0, 1)
        X_cont = (X_cont - means) / stds

    cat_cols = [c for c in categorical_features if c in clean_df.columns]
    if cat_cols:
        X_cat = pd.get_dummies(clean_df[cat_cols], drop_first=True, dtype=float)
        X = pd.concat([X_cont, X_cat], axis=1)
    else:
        X = X_cont.copy()

    X = sm.add_constant(X)
    logit_model = sm.Logit(y, X)
    fitted = logit_model.fit(disp=False, maxiter=200)

    if not fitted.mle_retvals.get("converged", True):
        warnings.warn(
            "Logistic regression did NOT converge. Coefficient estimates are "
            "unreliable. Consider removing near-collinear covariates or "
            "increasing maxiter.",
            UserWarning, stacklevel=2,
        )

    vif_df = compute_vif(X)

    params = fitted.params
    conf = fitted.conf_int()
    conf.columns = ["ci_lower_beta", "ci_upper_beta"]

    results = pd.DataFrame({
        "feature": params.index,
        "beta": params.values,
        "std_error": fitted.bse.values,
        "z_statistic": fitted.tvalues.values,
        "p_value": fitted.pvalues.values,
        "odds_ratio": np.exp(params.values),
        "ci_lower_or": np.exp(conf["ci_lower_beta"].values),
        "ci_upper_or": np.exp(conf["ci_upper_beta"].values),
    })

    finite_vifs = vif_df["vif"].dropna()
    metadata = {
        "nobs": int(fitted.nobs),
        "n_original": int(n_original),
        "n_excluded_missing": int(n_excluded),
        "converged": bool(fitted.mle_retvals.get("converged", True)),
        "llf": float(fitted.llf),
        "llnull": float(fitted.llnull),
        "llr_pvalue": float(fitted.llr_pvalue),
        "prsquared": float(fitted.prsquared),
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "max_vif": float(finite_vifs.max()) if not finite_vifs.empty else float("nan"),
        "n_undefined_vif": int(vif_df["vif"].isna().sum()),
    }

    return results, vif_df, metadata
