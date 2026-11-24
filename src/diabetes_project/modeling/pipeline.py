import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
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
    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
        scale = True
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=100, max_depth=15, min_samples_leaf=4, class_weight="balanced",
            n_jobs=-1, random_state=42,
        )
        scale = False
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preprocessor", make_preprocessor(X, scale)), ("model", estimator)])


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "brier_score": brier_score_loss(y, probabilities),
    }


def permutation_ranking(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    result = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=3, random_state=42, n_jobs=-1,
    )
    return pd.DataFrame({
        "feature": X.columns,
        "permutation_importance_mean": result.importances_mean,
        "permutation_importance_std": result.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)
