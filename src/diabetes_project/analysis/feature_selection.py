"""Explainable AI Feature Selection and Stability Analysis.

This module implements:

1. Cross-validation Permutation Feature Importance with stability evaluation.
2. SHAP (TreeExplainer) extraction for Random Forest pipelines.

Permutation Importance
----------------------
Features are evaluated by measuring the drop in ROC-AUC when each feature's
values are randomly permuted on the *validation fold* (i.e. data the model
was not trained on).  A positive importance means the feature genuinely
contributes; a negative or zero importance means the feature adds no
discriminative signal beyond chance.

Stability definition
--------------------
``stability_score`` = proportion of CV folds in which the feature's
permutation importance is strictly positive (> 0).  A stability_score of 1.0
means the feature was consistently useful across *all* folds.

Selection criterion
-------------------
A feature is **selected** when both:
  (a) mean permutation importance > 0  (positive net contribution)
  (b) stability_score >= 0.8          (positive in ≥ 80 % of folds)

Threshold rationale
-------------------
The 80 % stability threshold ensures we only retain features that are
consistently informative across different training subsets, not just
occasionally useful due to random variation.  The mean > 0 guard prevents
features with high variance but negative net contributions from slipping
through.

Fallback behaviour
------------------
If no features pass the selection criterion (which can happen with very small
datasets or uninformative feature sets), the caller MUST fall back to the
*full eligible feature list* for that group.  This is enforced in
``run_full_research.py`` and explicitly documented there.

SHAP values
-----------
TreeSHAP values are extracted for the positive class (diabetes = 1).
Feature names in the SHAP output correspond to preprocessed column names
(e.g. one-hot-encoded categories become ``categorical__sex_Female``); the
``cleaned_feature_names`` list strips the ``numeric__`` and
``categorical__`` prefixes for readability.

Causality disclaimer
--------------------
SHAP values quantify the marginal *predictive contribution* of each feature
to the model's output.  They measure statistical associations within the
model — they do NOT imply causal relationships between features and diabetes
status.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
import shap


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SELECTION_STABILITY_THRESHOLD = 0.8  # proportion of folds that must be > 0
SELECTION_MEAN_THRESHOLD = 0.0       # mean importance must be strictly positive


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def evaluate_cv_permutation_importance(
    model_factory: Callable[[pd.DataFrame], object],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 3,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate permutation feature importance across Stratified K-Fold splits.

    Leakage prevention
    ------------------
    * Each fold's model is fitted on training indices only.
    * Permutation importance is computed on the *held-out validation* fold.
    * ``X`` and ``y`` passed here must come exclusively from the **training
      partition** of the outer train/test split.

    Parameters
    ----------
    model_factory : callable(X_train) → unfitted sklearn-compatible estimator
    X             : Feature DataFrame (training data only).
    y             : Binary target Series aligned with X.
    n_splits      : Number of CV folds (default 5).
    n_repeats     : Number of permutation repeats per fold (default 3).
    scoring       : Scoring metric for permutation importance.
    random_state  : Base random seed; each fold uses ``random_state + fold_idx``.

    Returns
    -------
    DataFrame with columns:
        feature, permutation_importance_mean, permutation_importance_std,
        stability_score, selected, rank
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_importances: list[np.ndarray] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        model = model_factory(X_train_fold)
        model.fit(X_train_fold, y_train_fold)

        perm_res = permutation_importance(
            model,
            X_val_fold,
            y_val_fold,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state + fold_idx,
            n_jobs=-1,
        )
        fold_importances.append(perm_res.importances_mean)

    importance_matrix = np.array(fold_importances)  # shape: (n_splits, n_features)

    mean_imp = np.mean(importance_matrix, axis=0)
    std_imp = np.std(importance_matrix, axis=0)
    # Stability: proportion of folds where permutation importance > 0
    stability = np.mean(importance_matrix > SELECTION_MEAN_THRESHOLD, axis=0)

    results_df = pd.DataFrame({
        "feature": X.columns,
        "permutation_importance_mean": mean_imp,
        "permutation_importance_std": std_imp,
        "stability_score": stability,
        "selected": (mean_imp > SELECTION_MEAN_THRESHOLD) & (stability >= SELECTION_STABILITY_THRESHOLD),
    }).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)

    results_df["rank"] = np.arange(1, len(results_df) + 1)
    return results_df


def compute_shap_explanations(
    fitted_pipeline,
    X_sample: pd.DataFrame,
    max_samples: int = 500,
    random_state: int = 42,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Compute TreeSHAP values for a Random Forest sklearn Pipeline.

    Parameters
    ----------
    fitted_pipeline : Fitted sklearn Pipeline with named steps
                      ``preprocessor`` (ColumnTransformer) and ``model``
                      (RandomForestClassifier).
    X_sample        : Raw (pre-transform) feature DataFrame — must use the
                      same column names the pipeline was trained on.
    max_samples     : Cap on background sample size (for speed).
    random_state    : Random seed for subsampling.

    Returns
    -------
    shap_vals_class1 : np.ndarray shape (n_samples, n_features_transformed)
        SHAP values for the positive class (diabetes = 1).
    X_transformed_df : pd.DataFrame
        Preprocessed feature values aligned with SHAP values.
    cleaned_feature_names : list[str]
        Preprocessed feature names with ``numeric__`` / ``categorical__``
        prefixes stripped for readability.

    Notes
    -----
    Feature names in ``X_transformed_df`` correspond to the preprocessor's
    output *after* one-hot encoding.  E.g. ``sex_Female``, ``sex_Male``.
    These differ from the raw input column names.
    """
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(max_samples, random_state=random_state)

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    rf_model = fitted_pipeline.named_steps["model"]

    # Transform features using fitted pipeline preprocessor
    X_transformed = preprocessor.transform(X_sample)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    # Retrieve feature names from ColumnTransformer
    feature_names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if hasattr(trans, "get_feature_names_out"):
            names = trans.get_feature_names_out(cols)
            feature_names.extend(names)
        elif hasattr(trans, "named_steps") and "encoder" in trans.named_steps:
            names = trans.named_steps["encoder"].get_feature_names_out(cols)
            feature_names.extend(names)
        else:
            feature_names.extend(cols)

    # Strip sklearn ColumnTransformer prefixes for readability
    cleaned_feature_names = [
        str(f).replace("numeric__", "").replace("categorical__", "")
        for f in feature_names
    ]

    # Initialize TreeExplainer and compute SHAP values
    explainer = shap.TreeExplainer(rf_model)
    raw_shap_values = explainer.shap_values(X_transformed)

    # For binary classification, extract SHAP values for class 1 (positive)
    if isinstance(raw_shap_values, list):
        shap_vals_class1 = raw_shap_values[1]
    elif len(raw_shap_values.shape) == 3:
        shap_vals_class1 = raw_shap_values[:, :, 1]
    else:
        shap_vals_class1 = raw_shap_values

    X_transformed_df = pd.DataFrame(X_transformed, columns=cleaned_feature_names)
    return shap_vals_class1, X_transformed_df, cleaned_feature_names
