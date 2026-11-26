"""[DEPRECATED] Legacy analysis script — use run_full_research.py instead.

This file is preserved for historical reference only.  It implements an older
single-pass permutation approach (trained on a subsample, evaluated on a
*validation* subsample) that:

  - Does NOT perform cross-validation stability analysis.
  - Does NOT generate any figures.
  - Does NOT match the published results in the README / paper.

To reproduce all published results, run::

    python run_full_research.py

Do NOT use this script for any research reporting or academic submission.
"""
raise SystemExit(
    "\n"
    "ERROR: run_analysis.py is deprecated.\n"
    "       Run  python run_full_research.py  instead.\n"
)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.config import DATA_PATH, RANDOM_STATE, REPORT_TABLES
from diabetes_project.analysis.statistics import compare_groups
from diabetes_project.data.load_data import load_csv
from diabetes_project.data.validation import (
    build_quality_report, feature_eligibility, target_summary,
)
from diabetes_project.modeling.pipeline import evaluate_model, make_model, permutation_ranking


def main() -> None:
    df = load_csv(DATA_PATH)
    target = "diabetes_status"
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    df[target] = pd.to_numeric(df[target], errors="coerce")

    quality = build_quality_report(df, target)
    eligibility = feature_eligibility(df, target)
    quality.to_csv(REPORT_TABLES / "data_quality.csv", index=False)
    eligibility.to_csv(REPORT_TABLES / "feature_eligibility.csv", index=False)
    target_summary(df, target).to_csv(REPORT_TABLES / "target_summary.csv", index=False)
    pd.DataFrame({"column": df.columns}).to_csv(REPORT_TABLES / "data_dictionary_columns.csv", index=False)

    labelled = df[df[target].notna()].copy()
    y = labelled[target].astype(int)
    eligible = eligibility.query("eligible == True")["feature"].tolist()
    analysis_features = eligible[:]
    compare_groups(labelled, target, analysis_features).to_csv(
        REPORT_TABLES / "group_comparisons.csv", index=False
    )
    group_a = eligibility.query(
        "eligible == True and feature_group == 'demographic_socioeconomic_lifestyle'"
    )["feature"].tolist()
    group_b = eligibility.query("eligible == True")["feature"].tolist()
    split = train_test_split(
        labelled, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    train, holdout = split
    valid, test = train_test_split(
        holdout, test_size=0.50, stratify=holdout[target], random_state=RANDOM_STATE
    )
    pd.DataFrame({
        "split": ["train", "validation", "test"],
        "rows": [len(train), len(valid), len(test)],
        "positive_rate": [train[target].mean(), valid[target].mean(), test[target].mean()],
    }).to_csv(REPORT_TABLES / "data_splits.csv", index=False)

    # Use a fixed, training-only sample for the expensive feature-ranking step.
    selection_train = train.sample(min(20000, len(train)), random_state=RANDOM_STATE)
    selection_valid = valid.sample(min(10000, len(valid)), random_state=RANDOM_STATE)
    results = []
    selected_by_group = {}
    for group_name, features in (("A", group_a), ("B", group_b)):
        if not features:
            continue
        X_train = selection_train[features]
        X_valid = selection_valid[features]
        model = make_model("random_forest", X_train)
        model.fit(X_train, selection_train[target].astype(int))
        ranking = permutation_ranking(model, X_valid, selection_valid[target].astype(int))
        ranking["feature_group"] = group_name
        ranking["selected"] = ranking["permutation_importance_mean"] > 0
        ranking.to_csv(REPORT_TABLES / f"permutation_importance_group_{group_name}.csv", index=False)
        selected = ranking.loc[ranking["selected"], "feature"].tolist()
        selected_by_group[group_name] = selected
        for model_name in ("logistic_regression", "random_forest"):
            chosen = selected or features
            fitted = make_model(model_name, train[chosen])
            fitted.fit(train[chosen], train[target].astype(int))
            metrics = evaluate_model(fitted, valid[chosen], valid[target].astype(int))
            results.append({
                "model": model_name, "feature_group": group_name,
                "selected_feature_count": len(chosen), **metrics,
            })
    pd.DataFrame(results).to_csv(REPORT_TABLES / "model_comparison_validation.csv", index=False)

    # The test set is touched only after model/feature decisions are complete.
    final_rows = []
    for group_name, features in (("A", group_a), ("B", group_b)):
        chosen = selected_by_group.get(group_name) or features
        for model_name in ("logistic_regression", "random_forest"):
            fitted = make_model(model_name, train[chosen])
            fitted.fit(train[chosen], train[target].astype(int))
            final_rows.append({
                "model": model_name, "feature_group": group_name,
                "selected_feature_count": len(chosen),
                **evaluate_model(fitted, test[chosen], test[target].astype(int)),
            })
    pd.DataFrame(final_rows).to_csv(REPORT_TABLES / "model_comparison_test.csv", index=False)
    print(f"Loaded {len(df):,} rows and {df.shape[1]:,} columns.")
    print(f"Excluded {df[target].isna().sum():,} rows with missing target.")
    print(f"Eligible features: {len(eligible)}; group A: {len(group_a)}; group B: {len(group_b)}.")


if __name__ == "__main__":
    main()
