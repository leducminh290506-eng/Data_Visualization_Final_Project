import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
from statsmodels.stats.multitest import multipletests


def _cramers_v(table: pd.DataFrame) -> float:
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n if n else np.nan
    r, k = table.shape
    return float(np.sqrt(phi2 / max(1, min(k - 1, r - 1))))


def compare_groups(df: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        values = df[[target, feature]].dropna()
        if values[feature].nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(values[feature]):
            first = values.loc[values[target] == 0, feature]
            second = values.loc[values[target] == 1, feature]
            if len(first) == 0 or len(second) == 0:
                continue
            statistic, p_value = mannwhitneyu(first, second, alternative="two-sided")
            pooled = np.sqrt((first.var() + second.var()) / 2)
            effect = (second.mean() - first.mean()) / pooled if pooled else np.nan
            rows.append({
                "feature": feature, "test": "Mann-Whitney U",
                "statistic": statistic, "p_value": p_value,
                "effect_size": effect, "effect_size_name": "standardized mean difference",
                "n_group_0": len(first), "n_group_1": len(second),
            })
        else:
            table = pd.crosstab(values[feature], values[target])
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            statistic, p_value, _, _ = chi2_contingency(table)
            rows.append({
                "feature": feature, "test": "Chi-square",
                "statistic": statistic, "p_value": p_value,
                "effect_size": _cramers_v(table), "effect_size_name": "Cramer's V",
                "n_group_0": int((values[target] == 0).sum()),
                "n_group_1": int((values[target] == 1).sum()),
            })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["adjusted_p_value"] = multipletests(result["p_value"], method="fdr_bh")[1]
    return result
