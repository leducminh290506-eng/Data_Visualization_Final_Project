"""Machine Learning Modeling Pipeline for RQ3.

Models implemented
------------------
Logistic Regression (LR)
    sklearn LogisticRegression with L2 regularisation (C=1.0, solver='lbfgs').
    Continuous features are median-imputed then standard-scaled.  Categorical
    features are mode-imputed then one-hot-encoded.  ``class_weight='balanced'``
    compensates for the class imbalance present in this dataset.
    max_iter=500 is set to ensure convergence on large feature sets.

Random Forest (RF)
    sklearn RandomForestClassifier — a bagged ensemble of CART decision trees.
    Key hyperparameters (baseline, not tuned):
        n_estimators     = 100  (number of trees; higher reduces variance)
        max_depth        = 15   (limits tree depth to prevent overfitting)
        min_samples_leaf = 4    (minimum leaf size for regularisation)
        class_weight     = 'balanced' (adjusts sample weights inversely
                           proportional to class frequencies)
        n_jobs           = -1   (parallelises across all CPU cores)
        random_state     = 42   (reproducibility)
    No hyperparameter search was performed; these defaults were chosen to give
    a reasonable bias–variance balance.  Future work should use RandomizedSearchCV.

Preprocessing
-------------
Both models share the same ColumnTransformer preprocessing:
  Numeric  → median imputation → (optional z-scoring for LR only)
  Categorical → mode imputation → OneHotEncoder(handle_unknown='ignore',
                                                min_frequency=2)

The preprocessor is *fitted on training data only* and applied to val/test.

Evaluation metrics
------------------
ROC-AUC     Area Under the Receiver Operating Characteristic curve.
            Measures discrimination ability across all thresholds.
            Range 0–1; higher is better.

PR-AUC      Area Under the Precision-Recall curve (Average Precision).
            More informative than ROC-AUC for imbalanced classes.
            Range 0–1; higher is better.

Accuracy    Proportion of correctly classified samples.
            Can be misleading with class imbalance.

Precision   Of predicted positives, the fraction truly positive.
            Relevant when false positives are costly.

Recall      Of actual positives, the fraction correctly identified
(Sensitivity). Relevant when false negatives are costly.

F1-score    Harmonic mean of Precision and Recall.
            Balanced measure for imbalanced classification.

Specificity Of actual negatives, the fraction correctly identified
(True Neg.  (TN / (TN + FP)).  Complements Recall.
 Rate)

Brier Score Mean squared error between predicted probabilities and true
            labels.  Range 0–1; lower is better.  0.0 = perfect, 0.25 =
            uninformative (always predicts base rate).

Threshold
---------
All binary predictions use the default 0.50 probability threshold.
The threshold is not optimised; a clinical application should tune it on
the validation set using the precision-recall trade-off.

Calibration
-----------
Brier score provides a summary calibration measure.  A calibration plot
(reliability diagram) should be inspected if the model is used for
probability-based decision-making.

Causality disclaimer
--------------------
Feature importances (permutation, SHAP) reflect *predictive* contribution
within the model — they do NOT imply causal influence on diabetes status.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Pipeline construction helpers
# ---------------------------------------------------------------------------

def make_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    """Build a ColumnTransformer for the given feature matrix.

    The transformer is *not fitted here*. Call ``Pipeline.fit()`` on training
    data only.
    """
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_steps: list[tuple] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
        ]), categorical),
    ])


def make_model(model_name: str, X: pd.DataFrame) -> Pipeline:
    """Construct an unfitted sklearn Pipeline for the named model."""
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            C=1.0,
            random_state=42,
        )
        scale = True
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )
        scale = False
    else:
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Choose 'logistic_regression' or 'random_forest'."
        )
    return Pipeline([("preprocessor", make_preprocessor(X, scale)), ("model", estimator)])


# ---------------------------------------------------------------------------
# Evaluation & Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def _metrics_from_outputs(
    y_true: np.ndarray | pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Compute all 8 classification metrics from precomputed outputs."""
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute all classification metrics for a fitted pipeline."""
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]
    return _metrics_from_outputs(y, predictions, probabilities)


def bootstrap_ci(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    metric: str = "roc_auc",
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap CI for a single metric on test outputs.

    Precomputes predictions/probabilities once for fast evaluation across
    bootstrap resamples.
    """
    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y, dtype=int)
    preds = np.asarray(model.predict(X))
    probs = np.asarray(model.predict_proba(X)[:, 1])
    n = len(y_arr)
    scores: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_boot = y_arr[idx]
        if np.unique(y_boot).size < 2:
            continue
        if metric == "roc_auc":
            scores.append(float(roc_auc_score(y_boot, probs[idx])))
        elif metric == "pr_auc":
            scores.append(float(average_precision_score(y_boot, probs[idx])))
        else:
            scores.append(_metrics_from_outputs(y_boot, preds[idx], probs[idx])[metric])

    alpha = (1.0 - ci_level) / 2.0
    return (
        float(np.percentile(scores, alpha * 100)),
        float(np.percentile(scores, (1.0 - alpha) * 100)),
    )


def paired_bootstrap_diff_ci(
    model_a: Pipeline,
    X_a: pd.DataFrame,
    model_b: Pipeline,
    X_b: pd.DataFrame,
    y: pd.Series,
    metrics: tuple[str, ...] = ("roc_auc", "pr_auc"),
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> list[dict[str, float | str]]:
    """Compute paired bootstrap 95% CIs for (Set B - Set A) metric differences.

    Resamples the exact same observation indices for both models on the test
    set so subject-level correlation is properly preserved.
    """
    y_arr = np.asarray(y, dtype=int)
    prob_a = np.asarray(model_a.predict_proba(X_a)[:, 1])
    prob_b = np.asarray(model_b.predict_proba(X_b)[:, 1])
    pred_a = np.asarray(model_a.predict(X_a))
    pred_b = np.asarray(model_b.predict(X_b))

    point_a = _metrics_from_outputs(y_arr, pred_a, prob_a)
    point_b = _metrics_from_outputs(y_arr, pred_b, prob_b)

    rng = np.random.default_rng(random_state)
    n = len(y_arr)
    boot_diffs: dict[str, list[float]] = {m: [] for m in metrics}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_boot = y_arr[idx]
        if np.unique(y_boot).size < 2:
            continue
        for m in metrics:
            if m == "roc_auc":
                val_a = float(roc_auc_score(y_boot, prob_a[idx]))
                val_b = float(roc_auc_score(y_boot, prob_b[idx]))
            elif m == "pr_auc":
                val_a = float(average_precision_score(y_boot, prob_a[idx]))
                val_b = float(average_precision_score(y_boot, prob_b[idx]))
            else:
                val_a = _metrics_from_outputs(y_boot, pred_a[idx], prob_a[idx])[m]
                val_b = _metrics_from_outputs(y_boot, pred_b[idx], prob_b[idx])[m]
            boot_diffs[m].append(val_b - val_a)

    alpha = (1.0 - ci_level) / 2.0
    rows: list[dict[str, float | str]] = []
    for m in metrics:
        diffs = np.asarray(boot_diffs[m], dtype=float)
        diff_point = float(point_b[m] - point_a[m])
        ci_lo = float(np.percentile(diffs, alpha * 100))
        ci_hi = float(np.percentile(diffs, (1.0 - alpha) * 100))
        rows.append({
            "metric": m,
            "score_set_A": float(point_a[m]),
            "score_set_B": float(point_b[m]),
            "diff_B_minus_A": diff_point,
            "ci_lower_95": ci_lo,
            "ci_upper_95": ci_hi,
            "ci_excludes_zero": bool((ci_lo > 0) or (ci_hi < 0)),
        })
    return rows


def permutation_ranking(
    model: Pipeline, X: pd.DataFrame, y: pd.Series
) -> pd.DataFrame:
    """Single-pass permutation importance (used only by legacy scripts).

    Prefer ``evaluate_cv_permutation_importance`` from ``feature_selection``
    for the main pipeline — it provides cross-validated stability scores.
    """
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=3, random_state=42, n_jobs=-1,
    )
    return pd.DataFrame({
        "feature": X.columns,
        "permutation_importance_mean": result.importances_mean,
        "permutation_importance_std": result.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)
