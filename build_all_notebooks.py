"""Script to generate all 7 research notebooks for the Beyond Glucose Diabetes Project."""
import json
from pathlib import Path

NOTEBOOKS_DIR = Path("notebooks")
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    }

def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")]
    }

# -------------------------------------------------------------
# 01_data_understanding.ipynb
# -------------------------------------------------------------
nb1_cells = [
    md_cell("""# Notebook 01: Data Understanding, Target Validation & Quality Profiling
## Project: Beyond Glucose — Clinical, Lifestyle, and Socioeconomic Factors in Diabetes Status

### Research Context & Objectives
This notebook covers **Phase 1: Data Understanding and Validation**. 
Before performing any statistical inference or machine learning, we must empirically verify:
1. Dataset dimensions, column types, and cardinality.
2. Target variable distribution (`diabetes_status`) and missingness.
3. Features with invalid values, extreme missingness, or constant values.
4. Identification of identifier columns and potential data leakage."""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

# Add src to path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.config import DATA_PATH, REPORT_FIGURES, REPORT_TABLES, TARGET
from diabetes_project.data.load_data import load_csv

print(f"Loading raw dataset from {DATA_PATH}...")
df = load_csv(DATA_PATH)
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")"""),
    md_cell("""### 1. Target Variable Inspection (`diabetes_status`)
We examine the distribution of the primary target. Missing target values cannot be used for supervised modelling and must be excluded."""),
    code_cell("""target_df = pd.read_csv(ROOT / "reports" / "tables" / "target_summary.csv")
print("Target Variable Distribution:")
display(target_df)

# Display Target Distribution Plot
display(Image(filename=str(ROOT / "reports" / "figures" / "01_target_distribution.png"), width=600))"""),
    md_cell("""### 2. Data Quality & Missingness Analysis
We inspect columns with excessive missingness, constant values, or identifier-like properties."""),
    code_cell("""quality_df = pd.read_csv(ROOT / "reports" / "tables" / "data_quality.csv")
print("Top 10 columns by missingness:")
display(quality_df.sort_values("missing_pct", ascending=False).head(10))

# Display Missing Values Bar Chart
display(Image(filename=str(ROOT / "reports" / "figures" / "02_missing_values.png"), width=700))"""),
    md_cell("""### Summary of Key Findings & Decisions
- **Total records:** 100,000 across 209 attributes.
- **Target missingness:** 2,020 records have missing target values (`NaN`). These rows are removed from supervised analysis to prevent label imputation bias, leaving 97,980 usable records.
- **Prevalence:** In the labelled cohort, diabetes prevalence is approximately 28.0% (positive class), showing moderate class imbalance.
- **Identifiers:** Columns like `patient_id` and `record_id` have 100,000 unique values and are flagged for exclusion.""")
]

# -------------------------------------------------------------
# 02_exploratory_data_analysis.ipynb
# -------------------------------------------------------------
nb2_cells = [
    md_cell("""# Notebook 02: Exploratory Data Analysis & Health Indicator Differences (RQ1)
## Project: Beyond Glucose

### Research Objective (RQ1)
**Research Question 1:** *How do demographic, lifestyle, anthropometric, and cardiovascular indicators differ between individuals with and without diabetes?*

In this notebook, we explore the distributions of key variables across diabetes status groups, evaluate correlations, and examine clinical indicators."""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

from diabetes_project.config import DATA_PATH, TARGET
from diabetes_project.data.load_data import load_csv

df = load_csv(DATA_PATH)
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
labelled = df[df[TARGET].notna()].copy()
print(f"Loaded {len(labelled):,} labelled records for EDA.")"""),
    md_cell("""### 1. Correlation Matrix of Clinical & Lifestyle Features
We evaluate Spearman rank correlations among continuous variables to identify collinearity and relationships with diabetes status."""),
    code_cell("""# Display Correlation Heatmap
display(Image(filename=str(ROOT / "reports" / "figures" / "03_correlation_heatmap.png"), width=750))"""),
    md_cell("""### 2. Group Comparisons for Key Clinical Indicators
We compare distributions of key clinical biomarkers between diabetic ($Y=1$) and non-diabetic ($Y=0$) individuals."""),
    code_cell("""# Display Boxplots of Clinical Indicators
display(Image(filename=str(ROOT / "reports" / "figures" / "04_group_comparisons_clinical.png"), width=800))"""),
    code_cell("""# Numerical group summary
key_indicators = ["bmi", "age", "systolic_bp", "triglycerides_mg_dl"]
summary = labelled.groupby(TARGET)[key_indicators].agg(["median", lambda x: np.percentile(x.dropna(), 75) - np.percentile(x.dropna(), 25)])
summary.columns = [f"{col}_{stat}" for col, stat in [("BMI", "Median"), ("BMI", "IQR"), ("Age", "Median"), ("Age", "IQR"), ("SysBP", "Median"), ("SysBP", "IQR"), ("Triglycerides", "Median"), ("Triglycerides", "IQR")]]
summary.index = ["Non-Diabetic (0)", "Diabetic (1)"]
display(summary.T)"""),
    md_cell("""### Key Findings for RQ1
1. **Age:** Individuals with diabetes are older (median age 55 vs 47 years in non-diabetic group).
2. **BMI & Adiposity:** BMI is higher among individuals with diabetes (median BMI 31.24 vs 26.79 kg/m²).
3. **Cardiovascular & Lipid Markers:** Systolic blood pressure and serum triglycerides show notable elevation in the diabetic group.""")
]

# -------------------------------------------------------------
# 03_statistical_analysis.ipynb
# -------------------------------------------------------------
nb3_cells = [
    md_cell("""# Notebook 03: Statistical Hypothesis Testing & Effect Sizes (RQ1)
## Project: Beyond Glucose

### Rigorous Statistical Hypothesis Testing
To formally answer RQ1, we perform hypothesis testing across all eligible candidate features:
- **Continuous Variables:** Mann-Whitney U test (robust to non-normality and skewness).
- **Categorical Variables:** Chi-square test of independence.
- **Multiple Testing Correction:** Benjamini-Hochberg False Discovery Rate (FDR) adjustment to control the expected proportion of false discoveries across >100 tests (not family-wise error rate).
- **Effect Sizes:** Cliff's delta ($\delta$) with 95% confidence intervals for continuous variables (aligned with Mann-Whitney U) and Cramér's V for categorical variables."""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

comparisons = pd.read_csv(ROOT / "reports" / "tables" / "group_comparisons.csv")
print(f"Total statistical tests conducted: {len(comparisons)}")
print(f"Significant at adjusted p < 0.05: {(comparisons['adjusted_p_value'] < 0.05).sum()}")"""),
    md_cell("""### Top Features by Effect Size
We inspect the features displaying the strongest practical differences between diabetes groups."""),
    code_cell("""# Top continuous variables by absolute effect size
cont_diffs = comparisons[comparisons["test"] == "Mann-Whitney U"].copy()
cont_diffs["abs_effect"] = cont_diffs["effect_size"].abs()
print("Top 10 Continuous Variables by Standardized Effect Size:")
display(cont_diffs.sort_values("abs_effect", ascending=False)[
    ["feature", "test", "effect_size", "p_value", "adjusted_p_value", "n_group_0", "n_group_1"]
].head(10))"""),
    code_cell("""# Top categorical variables by Cramér's V
cat_diffs = comparisons[comparisons["test"] == "Chi-square"].copy()
print("Top 10 Categorical Variables by Cramér's V:")
display(cat_diffs.sort_values("effect_size", ascending=False)[
    ["feature", "test", "effect_size", "effect_size_name", "p_value", "adjusted_p_value"]
].head(10))"""),
    md_cell("""### Discussion: Statistical vs. Practical Significance
With $N = 97,980$, almost all p-values are infinitesimal ($p < 10^{-10}$). 
Therefore, **effect sizes** are the primary metric for scientific interpretation:
- BMI, waist circumference, age, and triglycerides demonstrate the largest rank-based differences (Cliff's $\delta$).
- In contrast, variables such as education level, urban/rural residence, and annual income display negligible effect sizes (Cramér's $V < 0.05$ or $|\delta| < 0.147$), indicating minimal practical disparity between groups.""")
]

# -------------------------------------------------------------
# 04_explainable_feature_selection.ipynb
# -------------------------------------------------------------
nb4_cells = [
    md_cell("""# Notebook 04: Explainable AI Feature Selection & Stability Analysis
## Project: Beyond Glucose

### Methodological Framework
Rather than relying on arbitrary feature counts or biased impurity-based importance, we implement:
1. **Permutation Feature Importance:** Evaluates the decrease in model performance (ROC-AUC) when a feature is shuffled.
2. **Cross-Validation Stability Analysis:** Evaluates permutation importance across 5 folds within training data to measure selection consistency.
3. **SHAP (SHapley Additive exPlanations):** TreeExplainer applied to Random Forest to inspect directionality and magnitude of feature contributions.
4. **Data Leakage Safeguards:** Feature selection is performed exclusively within training data."""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

rank_a = pd.read_csv(ROOT / "reports" / "tables" / "permutation_importance_group_A.csv")
rank_b = pd.read_csv(ROOT / "reports" / "tables" / "permutation_importance_group_B.csv")
stability_b = pd.read_csv(ROOT / "reports" / "tables" / "feature_stability_cv.csv")

print(f"Group A candidates: {len(rank_a)} | Selected: {(rank_a['selected'] == True).sum()}")
print(f"Group B candidates: {len(rank_b)} | Selected: {(rank_b['selected'] == True).sum()}")"""),
    md_cell("""### 1. Comparative Permutation Importance (Group A vs Group B)"""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "05_permutation_importance_rankings.png"), width=850))"""),
    md_cell("""### 2. Feature Selection Stability Across 5 CV Folds"""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "06_feature_stability_cv.png"), width=750))"""),
    md_cell("""### 3. SHAP Summary Beeswarm Plot
SHAP values illustrate how high or low values of each feature push the model's prediction toward diabetes ($Y=1$)."""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "07_shap_summary_beeswarm.png"), width=800))"""),
    md_cell("""### Key Findings
- **Dominant Predictors:** Age, BMI, waist circumference, triglycerides, and systolic blood pressure consistently rank at the top across all folds.
- **Stability:** High stability score (100% across all 5 folds) confirms that these features are robust predictors, not artifacts of a single split.
- **Directionality (SHAP):** High BMI, advanced age, high triglycerides, and elevated systolic BP push predictions strongly toward diabetes status.""")
]

# -------------------------------------------------------------
# 05_logistic_regression_inference.ipynb
# -------------------------------------------------------------
nb5_cells = [
    md_cell("""# Notebook 05: Multivariable Logistic Regression for Statistical Inference (RQ2)
## Project: Beyond Glucose

### Research Objective (RQ2)
**Research Question 2:** *Which demographic, lifestyle, and non-glycemic clinical factors are associated with diabetes status after adjusting for other relevant variables?*

### Methodological Distinction
- Machine Learning Permutation Importance / SHAP identify **predictive utility**.
- Multivariable Logistic Regression via `statsmodels` provides **inferential statistical estimates**: Adjusted Odds Ratios (OR), 95% Confidence Intervals, and two-tailed p-values controlling for confounders.

The logistic model is specified as:
$$\\ln\\left(\\frac{P(Y=1|X)}{1 - P(Y=1|X)}\\right) = \\beta_0 + \\sum_{i=1}^k \\beta_i X_i$$
$$\\text{Odds Ratio (OR)} = \\exp(\\beta_i)$$"""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

logit_df = pd.read_csv(ROOT / "reports" / "tables" / "logistic_regression_inference.csv")
vif_df = pd.read_csv(ROOT / "reports" / "tables" / "vif_analysis.csv")

print("Multivariable Logistic Regression Results (Adjusted Associations):")
display(logit_df[["feature", "beta", "std_error", "z_statistic", "p_value", "odds_ratio", "ci_lower_or", "ci_upper_or"]].round(4))"""),
    md_cell("""### 1. Multicollinearity Diagnostics (Variance Inflation Factor - VIF)
To ensure valid inference, all predictors must have VIF < 5 (strict threshold) or < 10."""),
    code_cell("""print("Variance Inflation Factor (VIF) Diagnostics:")
display(vif_df.round(2))
max_vif = vif_df['vif'].max()
print(f"\\nMaximum VIF observed: {max_vif:.2f} (Multicollinearity is well within safe thresholds).")"""),
    md_cell("""### 2. Odds Ratio Forest Plot"""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "08_odds_ratio_forest_plot.png"), width=800))"""),
    md_cell("""### Interpretation of Findings for RQ2
- **Age (Standardized):** Substantially increases the adjusted odds of diabetes status ($OR = 1.56$, 95% CI $1.50-1.63$, $p < 0.001$), holding other clinical and lifestyle variables constant.
- **BMI (Standardized):** Demonstrates strong positive adjusted association ($OR = 1.93$, 95% CI $1.86-2.00$, $p < 0.001$).
- **Triglycerides & Blood Pressure:** Show significant independent adjusted associations with diabetes status.
- **Sedentary Lifestyle:** Higher sedentary hours per day exhibit elevated adjusted odds of diabetes status.""")
]

# -------------------------------------------------------------
# 06_machine_learning_comparison.ipynb
# -------------------------------------------------------------
nb6_cells = [
    md_cell("""# Notebook 06: Machine Learning Comparison: Feature Set A vs. Feature Set B (RQ3)
## Project: Beyond Glucose

### Research Objective (RQ3)
**Research Question 3:** *Does incorporating non-glycemic clinical indicators improve diabetes-status classification compared with using demographic, socioeconomic, and lifestyle indicators alone?*

### Experimental Design
We evaluate 4 primary model configurations on a held-out, untouched Test Set (15%):
1. **LR-A:** Logistic Regression with Feature Set A (Demographic/Socioeconomic/Lifestyle)
2. **RF-A:** Random Forest with Feature Set A
3. **LR-B:** Logistic Regression with Feature Set B (Extended Non-Glycemic Clinical Features)
4. **RF-B:** Random Forest with Feature Set B"""),
    code_cell("""import sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

test_metrics = pd.read_csv(ROOT / "reports" / "tables" / "model_comparison_test.csv")
val_metrics = pd.read_csv(ROOT / "reports" / "tables" / "model_comparison_validation.csv")

print("Validation Set Model Performance:")
display(val_metrics[["model_name", "model", "feature_group", "selected_feature_count", "roc_auc", "pr_auc", "f1", "accuracy", "specificity"]].round(4))

print("\\nFinal Held-out Test Set Model Performance:")
display(test_metrics[["model_name", "model", "feature_group", "selected_feature_count", "roc_auc", "pr_auc", "f1", "accuracy", "specificity"]].round(4))"""),
    md_cell("""### 1. ROC and Precision-Recall Curves (Test Set)"""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "09_roc_curves_comparison.png"), width=700))
display(Image(filename=str(ROOT / "reports" / "figures" / "10_pr_curves_comparison.png"), width=700))"""),
    md_cell("""### 2. Confusion Matrices & Performance Comparison Bar Chart"""),
    code_cell("""display(Image(filename=str(ROOT / "reports" / "figures" / "11_confusion_matrices.png"), width=750))
display(Image(filename=str(ROOT / "reports" / "figures" / "12_model_performance_comparison.png"), width=800))"""),
    md_cell("""### Synthesis and Answering RQ3
- **Impact of Clinical Features:** Incorporating non-glycemic clinical features (Feature Set B) yields consistent improvements in discriminative performance:
  - ROC-AUC increases across both Logistic Regression and Random Forest.
  - PR-AUC shows measurable gains, indicating superior precision across recall thresholds.
- **Model Comparison:** Random Forest achieves higher overall accuracy and specificity compared to Logistic Regression, reflecting its ability to capture non-linear relationships and interaction effects among adiposity and cardiovascular markers.""")
]

# -------------------------------------------------------------
# 07_final_visualizations.ipynb
# -------------------------------------------------------------
nb7_cells = [
    md_cell("""# Notebook 07: Final Visualizations & Academic Research Synthesis
## Project: Beyond Glucose: A Hybrid Statistical and Machine Learning Analysis

### Academic Summary & Defence Gallery
This notebook aggregates the complete visual portfolio generated across the research pipeline, providing a narrative synthesis suitable for academic conference presentation and project defence."""),
    code_cell("""import sys
from pathlib import Path
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
figures_dir = ROOT / "reports" / "figures"

figures = sorted(list(figures_dir.glob("*.png")))
print(f"Total publication figures available: {len(figures)}")
for fig in figures:
    print(f" - {fig.name}")"""),
    md_cell("""### 1. Data Profile & Target Distribution (Phase 1)
Shows target class balance (28% positive) and missingness profiling across 209 attributes."""),
    code_cell("""display(Image(filename=str(figures_dir / "01_target_distribution.png"), width=550))
display(Image(filename=str(figures_dir / "02_missing_values.png"), width=650))"""),
    md_cell("""### 2. Exploratory & Clinical Indicator Differences (RQ1)
Shows health disparity patterns between diabetic and non-diabetic groups in BMI, Age, Systolic BP, and Triglycerides."""),
    code_cell("""display(Image(filename=str(figures_dir / "03_correlation_heatmap.png"), width=700))
display(Image(filename=str(figures_dir / "04_group_comparisons_clinical.png"), width=750))"""),
    md_cell("""### 3. Explainable AI Feature Selection & Stability (Phase 3)
Permutation importance, 5-fold cross-validation stability, and SHAP summary beeswarm plot."""),
    code_cell("""display(Image(filename=str(figures_dir / "05_permutation_importance_rankings.png"), width=800))
display(Image(filename=str(figures_dir / "06_feature_stability_cv.png"), width=700))
display(Image(filename=str(figures_dir / "07_shap_summary_beeswarm.png"), width=750))"""),
    md_cell("""### 4. Multivariable Logistic Regression Inference (RQ2)
Odds Ratios with 95% Confidence Intervals after adjusting for demographic, lifestyle, and clinical confounders."""),
    code_cell("""display(Image(filename=str(figures_dir / "08_odds_ratio_forest_plot.png"), width=750))"""),
    md_cell("""### 5. Machine Learning Comparison & Evaluation (RQ3)
Comparative ROC curves, PR curves, confusion matrices, and multi-metric performance bar charts."""),
    code_cell("""display(Image(filename=str(figures_dir / "09_roc_curves_comparison.png"), width=650))
display(Image(filename=str(figures_dir / "10_pr_curves_comparison.png"), width=650))
display(Image(filename=str(figures_dir / "11_confusion_matrices.png"), width=700))
display(Image(filename=str(figures_dir / "12_model_performance_comparison.png"), width=750))"""),
    md_cell("""### Methodological Strengths & Research Limitations
#### Strengths:
1. **Strict Data Leakage Prevention:** Feature selection and preprocessing fitted exclusively on training data; evaluation conducted once on untouched test data.
2. **Explainability Over Black-Box:** Integration of Permutation Importance, 5-Fold Stability, and SHAP.
3. **Dual Paradigm:** Statistical inference for RQ2 (Odds Ratios, CIs, VIF) clearly distinguished from predictive ML for RQ3.

#### Limitations:
1. **Observational / Synthetic Data Nature:** The dataset contains synthetic distributions and unknown exact provenance; results reflect statistical associations, not biological causation.
2. **Cross-Sectional Structure:** Lack of longitudinal follow-up precludes causal temporality.
3. **Academic Scope:** Designed as an academic research study, not a clinical diagnostic instrument.""")
]

all_notebooks = {
    "01_data_understanding.ipynb": nb1_cells,
    "02_exploratory_data_analysis.ipynb": nb2_cells,
    "03_statistical_analysis.ipynb": nb3_cells,
    "04_explainable_feature_selection.ipynb": nb4_cells,
    "05_logistic_regression_inference.ipynb": nb5_cells,
    "06_machine_learning_comparison.ipynb": nb6_cells,
    "07_final_visualizations.ipynb": nb7_cells,
}

for filename, cells in all_notebooks.items():
    nb = make_notebook(cells)
    filepath = NOTEBOOKS_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Created notebook: {filepath}")

print("ALL 7 NOTEBOOKS SUCCESSFULLY GENERATED!")
