"""Explainable AI Feature Selection and Stability Analysis (Phase 3).

This module implements:
1. Cross-validation Permutation Feature Importance with stability evaluation across folds.
2. SHAP (TreeExplainer) extraction for Random Forest models.
"""
from typing import Callable, Optional
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
import shap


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
    
    Prevents leakage by evaluating permutation importance strictly on validation folds.
    Computes stability metrics across folds (consistency of ranking and selection).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_importances = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]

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
    # Selection stability: proportion of folds where importance > 0
    stability = np.mean(importance_matrix > 0, axis=0)

    results_df = pd.DataFrame({
        "feature": X.columns,
        "permutation_importance_mean": mean_imp,
        "permutation_importance_std": std_imp,
        "stability_score": stability,
        "selected": (mean_imp > 0) & (stability >= 0.8),
    }).sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)

    results_df["rank"] = np.arange(1, len(results_df) + 1)
    return results_df


def compute_shap_explanations(
    fitted_pipeline,
    X_sample: pd.DataFrame,
    max_samples: int = 500,
    random_state: int = 42,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Compute TreeSHAP values for a Random Forest pipeline.
    
    Extracts the fitted RandomForestClassifier and preprocessed features.
    
    Returns:
        shap_values: Array of SHAP values for class 1 (diabetes)
        X_transformed_df: DataFrame of preprocessed feature values
        feature_names: List of preprocessed feature names
    """
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(max_samples, random_state=random_state)

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    rf_model = fitted_pipeline.named_steps["model"]

    # Transform features using pipeline preprocessor
    X_transformed = preprocessor.transform(X_sample)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    # Retrieve feature names from ColumnTransformer
    feature_names = []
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

    # Clean feature names formatting
    cleaned_feature_names = [
        str(f).replace("numeric__", "").replace("categorical__", "")
        for f in feature_names
    ]

    # Initialize TreeExplainer
    explainer = shap.TreeExplainer(rf_model)
    raw_shap_values = explainer.shap_values(X_transformed)

    # For binary classification, handle shap_values dimension (list of arrays or 3D array)
    if isinstance(raw_shap_values, list):
        # Class 1 (positive class)
        shap_vals_class1 = raw_shap_values[1]
    elif len(raw_shap_values.shape) == 3:
        shap_vals_class1 = raw_shap_values[:, :, 1]
    else:
        shap_vals_class1 = raw_shap_values

    X_transformed_df = pd.DataFrame(X_transformed, columns=cleaned_feature_names)

    return shap_vals_class1, X_transformed_df, cleaned_feature_names
