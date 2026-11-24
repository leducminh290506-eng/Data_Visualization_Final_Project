"""Generate remaining figures (07, 09, 10, 11, 12) and model evaluation tables."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.config import DATA_PATH, RANDOM_STATE, REPORT_FIGURES, REPORT_TABLES, TARGET
from diabetes_project.analysis.feature_selection import compute_shap_explanations
from diabetes_project.data.load_data import load_csv
from diabetes_project.modeling.pipeline import evaluate_model, make_model
from diabetes_project.visualization.plots import (
    plot_confusion_matrices, plot_model_comparison_bars, plot_pr_curves,
    plot_roc_curves, plot_shap_summary,
)

def main():
    print("Loading data...")
    df = load_csv(DATA_PATH)
    target = TARGET
    df[target] = pd.to_numeric(df[target], errors="coerce")
    labelled = df[df[target].notna()].copy()
    y = labelled[target].astype(int)

    train_df, holdout_df = train_test_split(labelled, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    valid_df, test_df = train_test_split(holdout_df, test_size=0.50, stratify=holdout_df[target], random_state=RANDOM_STATE)

    # Load selected features from already computed permutation importance
    ranking_a = pd.read_csv(REPORT_TABLES / "permutation_importance_group_A.csv")
    ranking_b = pd.read_csv(REPORT_TABLES / "permutation_importance_group_B.csv")

    selected_a = ranking_a.query("selected == True")["feature"].tolist()
    if not selected_a:
        selected_a = ranking_a.head(20)["feature"].tolist()
    selected_b = ranking_b.query("selected == True")["feature"].tolist()
    if not selected_b:
        selected_b = ranking_b.head(30)["feature"].tolist()

    print(f"Features: Group A ({len(selected_a)}), Group B ({len(selected_b)})")

    # 1. SHAP (Figure 07)
    print("Fitting RF-B for SHAP...")
    train_fit_sample = train_df.sample(min(25000, len(train_df)), random_state=RANDOM_STATE)
    rf_b = make_model("random_forest", train_fit_sample[selected_b])
    rf_b.fit(train_fit_sample[selected_b], train_fit_sample[target].astype(int))

    print("Computing SHAP values...")
    shap_sample = train_df[selected_b].sample(200, random_state=RANDOM_STATE)
    shap_vals, X_trans_df, _ = compute_shap_explanations(rf_b, shap_sample, max_samples=200)
    plot_shap_summary(shap_vals, X_trans_df, REPORT_FIGURES / "07_shap_summary_beeswarm.png")
    print("Saved Figure 07 (SHAP summary).")

    # 2. Train 4 Models for RQ3
    models_config = {
        "LR-A": ("logistic_regression", selected_a),
        "RF-A": ("random_forest", selected_a),
        "LR-B": ("logistic_regression", selected_b),
        "RF-B": ("random_forest", selected_b),
    }

    fitted_models = {}
    val_rows = []
    test_rows = []

    y_train = train_fit_sample[target].astype(int)
    y_valid = valid_df[target].astype(int)
    y_test = test_df[target].astype(int)

    for name, (m_type, feats) in models_config.items():
        print(f"Training {name}...")
        model = make_model(m_type, train_fit_sample[feats])
        model.fit(train_fit_sample[feats], y_train)
        fitted_models[name] = (model, feats)

        val_rows.append({
            "model_name": name, "model": m_type, "feature_group": name[-1],
            "selected_feature_count": len(feats),
            **evaluate_model(model, valid_df[feats], y_valid),
        })
        test_rows.append({
            "model_name": name, "model": m_type, "feature_group": name[-1],
            "selected_feature_count": len(feats),
            **evaluate_model(model, test_df[feats], y_test),
        })

    val_df_res = pd.DataFrame(val_rows)
    test_df_res = pd.DataFrame(test_rows)
    val_df_res.to_csv(REPORT_TABLES / "model_comparison_validation.csv", index=False)
    test_df_res.to_csv(REPORT_TABLES / "model_comparison_test.csv", index=False)
    print("Saved model comparison tables.")

    # 3. Evaluation Plots (09, 10, 11, 12)
    print("Generating evaluation figures...")
    plot_roc_curves(fitted_models, test_df, y_test, REPORT_FIGURES / "09_roc_curves_comparison.png")
    plot_pr_curves(fitted_models, test_df, y_test, REPORT_FIGURES / "10_pr_curves_comparison.png")
    plot_confusion_matrices(fitted_models, test_df, y_test, REPORT_FIGURES / "11_confusion_matrices.png")
    plot_model_comparison_bars(test_df_res, REPORT_FIGURES / "12_model_performance_comparison.png")
    print("ALL REMAINING FIGURES SAVED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
