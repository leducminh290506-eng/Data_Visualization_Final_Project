"""Multivariable Logistic Regression for statistical inference (RQ2).

This module fits an inferential multivariable logistic regression using Statsmodels,
calculating Odds Ratios (OR), 95% Confidence Intervals, p-values, and VIF
multicollinearity diagnostics.
"""
from typing import Optional
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Calculate Variance Inflation Factor (VIF) for design matrix columns."""
    vif_data = []
    # Exclude constant from VIF reporting if present
    cols = [c for c in X.columns if c != "const"]
    for col in cols:
        col_idx = X.columns.get_loc(col)
        val = variance_inflation_factor(X.values, col_idx)
        vif_data.append({"feature": col, "vif": float(val)})
    return pd.DataFrame(vif_data).sort_values("vif", ascending=False)


def fit_multivariable_logistic_regression(
    df: pd.DataFrame,
    target: str,
    continuous_features: list[str],
    categorical_features: list[str],
    standardize_continuous: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit multivariable logistic regression using statsmodels.Logit.
    
    Returns:
        results_df: DataFrame containing beta, SE, z, p_value, OR, 95% CI
        vif_df: DataFrame containing VIF multicollinearity diagnostics
        model_metadata: Dict with pseudo R2, AIC, BIC, sample size, convergence
    """
    clean_df = df[[target] + continuous_features + categorical_features].dropna().copy()
    y = clean_df[target].astype(int)
    
    # Process continuous variables
    X_cont = clean_df[continuous_features].copy()
    if standardize_continuous:
        means = X_cont.mean()
        stds = X_cont.std().replace(0, 1)
        X_cont = (X_cont - means) / stds

    # Process categorical variables with dummy encoding
    if categorical_features:
        X_cat = pd.get_dummies(clean_df[categorical_features], drop_first=True, dtype=float)
        X = pd.concat([X_cont, X_cat], axis=1)
    else:
        X = X_cont

    # Add intercept constant
    X = sm.add_constant(X)
    
    # Fit model
    logit_model = sm.Logit(y, X)
    fitted = logit_model.fit(disp=False, maxiter=200)

    # Compute VIF
    vif_df = compute_vif(X)

    # Extract coefficients and Odds Ratios
    params = fitted.params
    conf = fitted.conf_int()
    conf.columns = ["ci_lower_beta", "ci_upper_beta"]
    
    pvalues = fitted.pvalues
    bse = fitted.bse

    results = pd.DataFrame({
        "feature": params.index,
        "beta": params.values,
        "std_error": bse.values,
        "z_statistic": fitted.tvalues.values,
        "p_value": pvalues.values,
        "odds_ratio": np.exp(params.values),
        "ci_lower_or": np.exp(conf["ci_lower_beta"].values),
        "ci_upper_or": np.exp(conf["ci_upper_beta"].values),
    })

    # Metadata
    metadata = {
        "nobs": int(fitted.nobs),
        "converged": bool(fitted.mle_retvals.get("converged", True)),
        "llf": float(fitted.llf),
        "llnull": float(fitted.llnull),
        "llr_pvalue": float(fitted.llr_pvalue),
        "prsquared": float(fitted.prsquared),
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
    }

    return results, vif_df, metadata
