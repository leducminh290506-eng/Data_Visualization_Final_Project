"""Statistical Hypothesis Testing for RQ1.

Tests used
----------
* Continuous features   : Mann-Whitney U (Wilcoxon rank-sum) — nonparametric,
  no normality assumption.
* Categorical features  : Chi-square test of independence (or Fisher's exact
  test for 2×2 tables where any expected cell count < 5). Expected cell
  frequencies are explicitly checked and reported.

Effect sizes
------------
* Continuous  : Cliff's delta (δ) — the natural, rank-based companion to the
  Mann-Whitney U statistic.  Range −1 … +1; interpreted as:
      |δ| < 0.147 → negligible, < 0.33 → small, < 0.474 → medium, ≥ 0.474 → large.
  95% confidence intervals are computed via stratified percentile bootstrap
  (O((n_a + n_b) log n_a) via sorted-array search) or Cliff's asymptotic
  dominance variance.
* Categorical : Cramér's V — symmetric association measure, 0 … 1.

Group descriptors
-----------------
  Median and IQR are reported for each continuous feature by group so that
  the reader can judge practical (not only statistical) significance.

Multiple-testing correction
---------------------------
  Benjamini-Hochberg (BH) procedure to control the **False Discovery Rate**
  (FDR) at α = 0.05.  This is *not* a family-wise error rate control method;
  BH controls the expected proportion of false discoveries among rejected
  hypotheses rather than bounding the probability of making any false discovery.

NOTE: Statistical significance (p_adj < 0.05) does not imply practical
significance.  Always interpret effect sizes alongside p-values.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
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


def _fast_cliffs_delta_point(a_sorted: np.ndarray, b: np.ndarray) -> float:
    """Compute Cliff's delta in O((n_a + n_b) log n_a) time given sorted ``a``."""
    n_a = len(a_sorted)
    lt = np.searchsorted(a_sorted, b, side="left")
    le = np.searchsorted(a_sorted, b, side="right")
    # For each b_j: P(b_j > a) - P(b_j < a) = (lt - (n_a - le)) / n_a
    return float(((lt - (n_a - le)) / n_a).mean())


def _cliffs_delta(
    a: pd.Series | np.ndarray,
    b: pd.Series | np.ndarray,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Return Cliff's delta and its 95% confidence interval.

    Uses O((n_a + n_b) log n_a) binary search instead of an O(n_a * n_b)
    pairwise matrix, allowing scaling to N ≈ 100,000 without memory blowup.
    Computes a stratified percentile bootstrap 95% CI when ``n_bootstrap > 0``
    and both groups have >= 5 observations, falling back to Cliff's asymptotic
    dominance variance otherwise.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    a_arr = a_arr[~np.isnan(a_arr)]
    b_arr = b_arr[~np.isnan(b_arr)]
    n_a, n_b = len(a_arr), len(b_arr)

    if n_a == 0 or n_b == 0:
        return np.nan, np.nan, np.nan

    a_sorted = np.sort(a_arr)
    delta = _fast_cliffs_delta_point(a_sorted, b_arr)

    if n_bootstrap > 0 and n_a >= 5 and n_b >= 5:
        rng = np.random.default_rng(random_state)
        boot_vals = np.empty(n_bootstrap, dtype=float)
        for i in range(n_bootstrap):
            ia = rng.integers(0, n_a, size=n_a)
            ib = rng.integers(0, n_b, size=n_b)
            boot_vals[i] = _fast_cliffs_delta_point(np.sort(a_arr[ia]), b_arr[ib])
        ci_lo = float(np.clip(np.percentile(boot_vals, 2.5), -1.0, 1.0))
        ci_hi = float(np.clip(np.percentile(boot_vals, 97.5), -1.0, 1.0))
        return delta, ci_lo, ci_hi

    # Asymptotic dominance variance fallback (Cliff, 1996; Feng, 2017)
    b_sorted = np.sort(b_arr)
    lt_b = np.searchsorted(a_sorted, b_arr, side="left")
    le_b = np.searchsorted(a_sorted, b_arr, side="right")
    d_b = (lt_b - (n_a - le_b)) / n_a

    lt_a = np.searchsorted(b_sorted, a_arr, side="left")
    le_a = np.searchsorted(b_sorted, a_arr, side="right")
    d_a = ((n_b - le_a) - lt_a) / n_b

    s_b2 = float(np.var(d_b, ddof=1)) if n_b > 1 else 0.0
    s_a2 = float(np.var(d_a, ddof=1)) if n_a > 1 else 0.0
    var_delta = (n_a * s_b2 + n_b * s_a2) / (n_a * n_b)
    se = float(np.sqrt(max(var_delta, 0.0)))
    z = 1.959964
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
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare feature distributions between diabetic and non-diabetic groups.

    Parameters
    ----------
    df           : DataFrame with ``target`` column coded 0 / 1.
    target       : Column name of the binary outcome.
    features     : Candidate feature names to test.
    n_bootstrap  : Bootstrap replicates for Cliff's delta 95% CI (default 200;
                   pass 0 to use asymptotic variance).
    random_state : Base seed for reproducible bootstrap CIs.
    """
    rows: list[dict] = []

    for idx, feature in enumerate(features):
        values = df[[target, feature]].dropna()
        if values[feature].nunique() < 2:
            continue

        g0 = values.loc[values[target] == 0, feature]
        g1 = values.loc[values[target] == 1, feature]

        if pd.api.types.is_numeric_dtype(values[feature]):
            if len(g0) == 0 or len(g1) == 0:
                continue
            statistic, p_value = mannwhitneyu(g0, g1, alternative="two-sided")

            delta, ci_lo, ci_hi = _cliffs_delta(
                g0, g1, n_bootstrap=n_bootstrap, random_state=random_state + idx
            )

            rows.append({
                "feature": feature,
                "test": "Mann-Whitney U",
                "statistic": float(statistic),
                "p_value": float(p_value),
                "median_group0": float(g0.median()),
                "iqr_group0": float(g0.quantile(0.75) - g0.quantile(0.25)),
                "median_group1": float(g1.median()),
                "iqr_group1": float(g1.quantile(0.75) - g1.quantile(0.25)),
                "n_group_0": int(len(g0)),
                "n_group_1": int(len(g1)),
                "effect_size": delta,
                "effect_size_name": "Cliff's delta",
                "effect_size_ci_lower": ci_lo,
                "effect_size_ci_upper": ci_hi,
                "min_expected_count": np.nan,
                "expected_cell_check_ok": True,
            })
        else:
            table = pd.crosstab(values[feature], values[target])
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue

            chi2, p_value, _, expected = chi2_contingency(table)
            min_expected = float(expected.min())
            pct_lt_5 = float((expected < 5).mean() * 100)
            v = _cramers_v(table)

            test_name = "Chi-square"
            statistic = float(chi2)
            expected_ok = (min_expected >= 1.0) and (pct_lt_5 <= 20.0)

            if table.shape == (2, 2) and min_expected < 5.0:
                odds_ratio_fisher, p_value = fisher_exact(table.to_numpy())
                test_name = "Fisher's exact"
                statistic = float(odds_ratio_fisher)
                expected_ok = True
            elif not expected_ok:
                warnings.warn(
                    f"Chi-square expected cell warning for '{feature}': "
                    f"min_expected={min_expected:.2f}, cells<5={pct_lt_5:.1f}%.",
                    UserWarning,
                    stacklevel=2,
                )

            rows.append({
                "feature": feature,
                "test": test_name,
                "statistic": statistic,
                "p_value": float(p_value),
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
                "min_expected_count": min_expected,
                "expected_cell_check_ok": bool(expected_ok),
            })

    result = pd.DataFrame(rows)
    if not result.empty:
        # BH FDR correction — controls False Discovery Rate, not family-wise error
        result["adjusted_p_value"] = multipletests(
            result["p_value"], method="fdr_bh"
        )[1]
    return result
