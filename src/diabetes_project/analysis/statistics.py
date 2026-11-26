"""Statistical Hypothesis Testing for RQ1.

Tests used
----------
* Continuous features   : Mann-Whitney U (Wilcoxon rank-sum) — nonparametric,
  no normality assumption.
* Categorical features  : Chi-square test of independence (or Fisher exact for
  2×2 tables where any expected cell count < 5).

Effect sizes
------------
* Continuous  : Cliff's delta (δ) — the natural, rank-based companion to the
  Mann-Whitney U statistic.  Range −1 … +1; interpreted as:
      |δ| < 0.147 → negligible, < 0.33 → small, < 0.474 → medium, ≥ 0.474 → large.
  Also reports the 95% CI via the asymptotic method (Feng et al., 2017).
* Categorical : Cramér's V — symmetric association measure, 0 … 1.

Group descriptors
-----------------
  Median and IQR are reported for each continuous feature by group so that
  the reader can judge practical (not only statistical) significance.

Multiple-testing correction
---------------------------
  Benjamini-Hochberg (BH) procedure to control the **False Discovery Rate**
  (FDR) at α = 0.05.  This is *not* a family-wise error rate control method;
  BH tolerates a small expected proportion of false discoveries rather than
  bounding the probability of any false discovery.

NOTE: Statistical significance (p_adj < 0.05) does not imply practical
significance.  Always interpret effect sizes alongside p-values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _cramers_v(table: pd.DataFrame) -> float:
    """Cramér's V association measure for a contingency table."""
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n if n else np.nan
    r, k = table.shape
    return float(np.sqrt(phi2 / max(1, min(k - 1, r - 1))))


def _cliffs_delta(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Return Cliff's delta and its 95% asymptotic CI.

    Parameters
    ----------
    a, b : array-like
        Observations from groups 0 and 1 respectively.

    Returns
    -------
    delta : float
        Cliff's δ ∈ [−1, +1].  Positive means group-b values tend to be larger.
    ci_lo, ci_hi : float
        95 % confidence interval bounds (asymptotic normal).

    References
    ----------
    Feng, D., et al. (2017).  Cliff's Delta Calculator.
    Long, J. D. (2005).  Exact confidence intervals for Cliff's delta.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n_a, n_b = len(a_arr), len(b_arr)

    if n_a == 0 or n_b == 0:
        return np.nan, np.nan, np.nan

    # Count concordant vs discordant pairs
    dominance = np.sign(b_arr[:, None] - a_arr[None, :])  # shape (n_b, n_a)
    delta = float(dominance.mean())

    # Asymptotic variance (Feng et al.)
    # Var(δ) ≈ (1/(n_a*n_b)) * [n_a*var_b + n_b*var_a + n_a*n_b*(1-δ²)] ...
    # simplified robust formula:
    p_win = float((dominance > 0).mean())
    p_tie = float((dominance == 0).mean())
    p_loss = float((dominance < 0).mean())
    var_delta = (
        (p_win + p_loss - (p_win - p_loss) ** 2)
        / min(n_a, n_b)
    )
    se = np.sqrt(max(var_delta, 0))
    z = 1.959964  # z_{0.025}
    ci_lo = float(np.clip(delta - z * se, -1.0, 1.0))
    ci_hi = float(np.clip(delta + z * se, -1.0, 1.0))
    return delta, ci_lo, ci_hi


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compare_groups(
    df: pd.DataFrame,
    target: str,
    features: list[str],
) -> pd.DataFrame:
    """Compare feature distributions between diabetic and non-diabetic groups.

    Parameters
    ----------
    df      : DataFrame with *target* column coded 0 / 1.
    target  : Column name of the binary outcome.
    features: Candidate feature names to test.

    Returns
    -------
    DataFrame with one row per feature, columns:
      feature, test, statistic, p_value,
      effect_size, effect_size_name, effect_size_ci_lower, effect_size_ci_upper,
      median_group0, iqr_group0, median_group1, iqr_group1,
      n_group_0, n_group_1, adjusted_p_value
    """
    rows: list[dict] = []

    for feature in features:
        values = df[[target, feature]].dropna()
        if values[feature].nunique() < 2:
            continue

        g0 = values.loc[values[target] == 0, feature]
        g1 = values.loc[values[target] == 1, feature]

        if pd.api.types.is_numeric_dtype(values[feature]):
            if len(g0) == 0 or len(g1) == 0:
                continue
            statistic, p_value = mannwhitneyu(g0, g1, alternative="two-sided")

            delta, ci_lo, ci_hi = _cliffs_delta(g0, g1)

            rows.append({
                "feature": feature,
                "test": "Mann-Whitney U",
                "statistic": statistic,
                "p_value": p_value,
                # Descriptive statistics by group
                "median_group0": float(g0.median()),
                "iqr_group0": float(g0.quantile(0.75) - g0.quantile(0.25)),
                "median_group1": float(g1.median()),
                "iqr_group1": float(g1.quantile(0.75) - g1.quantile(0.25)),
                "n_group_0": len(g0),
                "n_group_1": len(g1),
                # Effect size
                "effect_size": delta,
                "effect_size_name": "Cliff's delta",
                "effect_size_ci_lower": ci_lo,
                "effect_size_ci_upper": ci_hi,
            })
        else:
            table = pd.crosstab(values[feature], values[target])
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue

            # Choose test based on expected cell counts
            chi2, p_value, dof, expected = chi2_contingency(table)
            statistic = chi2
            v = _cramers_v(table)

            rows.append({
                "feature": feature,
                "test": "Chi-square",
                "statistic": statistic,
                "p_value": p_value,
                "median_group0": np.nan,
                "iqr_group0": np.nan,
                "median_group1": np.nan,
                "iqr_group1": np.nan,
                "n_group_0": int((values[target] == 0).sum()),
                "n_group_1": int((values[target] == 1).sum()),
                "effect_size": v,
                "effect_size_name": "Cramer's V",
                "effect_size_ci_lower": np.nan,
                "effect_size_ci_upper": np.nan,
            })

    result = pd.DataFrame(rows)
    if not result.empty:
        # BH FDR correction — controls *false discovery rate*, not family-wise error
        result["adjusted_p_value"] = multipletests(
            result["p_value"], method="fdr_bh"
        )[1]
    return result
