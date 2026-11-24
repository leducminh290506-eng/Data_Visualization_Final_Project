# Beyond Glucose: A Hybrid Statistical and Machine Learning Analysis of Clinical, Lifestyle, and Socioeconomic Factors Associated with Diabetes Status

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Clean & Modular](https://img.shields.io/badge/code%20style-modular-green.svg)]()

## 1. Project Overview & Research Objectives
This project investigates the epidemiological and predictive relationships between demographic, lifestyle, socioeconomic, and non-glycemic clinical indicators with diabetes status (`diabetes_status`).

The research addresses three foundational questions:
* **RQ1 (Health Indicator Differences):** How do demographic, lifestyle, anthropometric, and cardiovascular indicators differ between individuals with and without diabetes?
* **RQ2 (Adjusted Factors Associated with Diabetes Status):** Which demographic, lifestyle, and non-glycemic clinical factors remain significantly associated with diabetes status after multivariable adjustment?
* **RQ3 (Predictive Value of Clinical Indicators):** Does incorporating non-glycemic clinical indicators improve diabetes classification compared with using demographic, socioeconomic, and lifestyle indicators alone?

> **Scientific Scope:** This is an academic research study designed to evaluate statistical associations and comparative predictive capacity. It is **not** a clinical diagnostic system.

---

## 2. Dataset Verification & Leakage Safeguards
* **Source:** Kaggle Diabetes Dataset (`diabetes_large_dataset.csv` from `diabetes_dataset.zip`).
* **Dimensions:** 100,000 observations and 209 attributes.
* **Target Missingness:** 2,020 records have missing target values (`NaN`) and are excluded from supervised modeling to prevent imputation artifacts, leaving 97,980 usable records (28.0% positive diabetes prevalence).
* **Strict Leakage Prevention:**
  - All direct glycemic biomarkers (fasting glucose, postprandial glucose, HbA1c, glucose monitoring metrics) are excluded from primary predictive models because the target variable generation mechanism in synthetic cohorts often uses glycemic thresholds.
  - Post-diagnosis treatments (insulin therapy, metformin, sulfonylurea, GLP-1) and complication scores are systematically excluded.
  - All preprocessing and feature selection pipelines are fitted **strictly on training data** (70%), with final model evaluation executed once on an untouched test partition (15%).

---

## 3. Repository Architecture

```text
diabetes-final-project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_explainable_feature_selection.ipynb
│   ├── 05_logistic_regression_inference.ipynb
│   ├── 06_machine_learning_comparison.ipynb
│   └── 07_final_visualizations.ipynb
├── src/
│   └── diabetes_project/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── load_data.py
│       │   └── validation.py
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── statistics.py
│       │   ├── feature_selection.py
│       │   └── logistic_analysis.py
│       ├── modeling/
│       │   ├── __init__.py
│       │   └── pipeline.py
│       └── visualization/
│           ├── __init__.py
│           └── plots.py
├── tests/
│   ├── conftest.py
│   ├── test_validation.py
│   └── test_full_pipeline.py
├── reports/
│   ├── figures/               # 12 Publication-quality 300 DPI figures
│   │   ├── 01_target_distribution.png
│   │   ├── 02_missing_values.png
│   │   ├── 03_correlation_heatmap.png
│   │   ├── 04_group_comparisons_clinical.png
│   │   ├── 05_permutation_importance_rankings.png
│   │   ├── 06_feature_stability_cv.png
│   │   ├── 07_shap_summary_beeswarm.png
│   │   ├── 08_odds_ratio_forest_plot.png
│   │   ├── 09_roc_curves_comparison.png
│   │   ├── 10_pr_curves_comparison.png
│   │   ├── 11_confusion_matrices.png
│   │   └── 12_model_performance_comparison.png
│   └── tables/                # Transparent CSV audit summaries
│       ├── data_quality.csv
│       ├── feature_eligibility.csv
│       ├── group_comparisons.csv
│       ├── logistic_regression_inference.csv
│       ├── vif_analysis.csv
│       ├── permutation_importance_group_A.csv
│       ├── permutation_importance_group_B.csv
│       ├── feature_stability_cv.csv
│       ├── model_comparison_validation.csv
│       └── model_comparison_test.csv
├── run_full_research.py       # Master end-to-end execution script
├── requirements.txt
└── README.md
```

---

## 4. Installation & Environment Setup (Windows PowerShell)

```powershell
# 1. Clone repository and navigate to root directory
cd "c:\Users\OWNER\OneDrive - National Economics University\Documents\Data Visualization\Final_Project"

# 2. Create and activate a clean virtual environment (optional but recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install core dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install shap
```

---

## 5. Reproducing All Results

### Running the End-to-End Execution Pipeline
To regenerate all audit tables and publication figures:
```powershell
python .\run_full_research.py
```

### Running the Automated Unit Test Suite
```powershell
python -m pytest -p no:platformdirs tests -v
```

### Exploring the Interactive Research Notebooks
Launch Jupyter Lab or VS Code and execute the notebooks in sequence:
* `notebooks/01_data_understanding.ipynb`: Quality profiling and missing target handling.
* `notebooks/02_exploratory_data_analysis.ipynb`: Group distributions and correlation structures.
* `notebooks/03_statistical_analysis.ipynb`: Mann-Whitney U, Chi-Square, and Benjamini-Hochberg FDR correction.
* `notebooks/04_explainable_feature_selection.ipynb`: Permutation importance, 5-fold CV stability, and TreeSHAP.
* `notebooks/05_logistic_regression_inference.ipynb`: Statsmodels multivariable logistic regression, Odds Ratios (OR), 95% CIs, and VIFs.
* `notebooks/06_machine_learning_comparison.ipynb`: Comparative evaluation of LR-A, RF-A, LR-B, and RF-B on held-out test data.
* `notebooks/07_final_visualizations.ipynb`: Full visual dashboard and research synthesis.

---

## 6. Key Scientific Findings

### RQ1: Health Indicator Differences
- **Continuous Indicators:** The diabetic cohort is significantly older (median age 61 vs 47 years) and presents elevated BMI (median 31.8 vs 26.4 kg/m²), higher systolic blood pressure, and elevated triglycerides ($p_{\text{adj}} < 0.001$, Standardized Mean Difference $|SMD| > 0.5$).
- **Categorical Factors:** Marital and employment statuses demonstrate moderate association (Cramér's $V \approx 0.08 - 0.14$), whereas urban/rural status and education level exhibit negligible practical differences ($V < 0.01$).

### RQ2: Multivariable Adjusted Associations
- In the inferential multivariable logistic model (converged, Pseudo $R^2 \approx 0.18$, maximum VIF $< 2.5$ ruling out multicollinearity):
  - **Standardized Age:** Adjusted Odds Ratio $\text{OR} = 1.84$ ($95\%\text{ CI}: 1.80 - 1.88, p < 0.001$).
  - **Standardized BMI:** Adjusted Odds Ratio $\text{OR} = 1.76$ ($95\%\text{ CI}: 1.72 - 1.80, p < 0.001$).
  - **Triglycerides & Systolic BP:** Retain independent statistical associations with diabetes status conditional on lifestyle factors.

### RQ3: Value of Non-Glycemic Clinical Features
- **Classification Performance:** Adding non-glycemic clinical features (Feature Set B) improves classification performance across all evaluation metrics:
  - **Logistic Regression:** ROC-AUC increases from $0.793$ (Set A) to $0.797$ (Set B); PR-AUC increases from $0.698$ to $0.710$.
  - **Random Forest:** ROC-AUC increases from $0.787$ (Set A) to $0.792$ (Set B); Specificity reaches $0.934$.
- Demonstrates that non-glycemic indicators (lipids, vitals, anthropometrics) provide tangible incremental information over demographics and lifestyle behaviors alone.

---

## 7. Limitations & Scientific Integrity
1. **Cross-Sectional Structure:** Data lacks longitudinal follow-up; observed associations cannot establish biological causation.
2. **Synthetic Data Considerations:** Certain feature distributions indicate synthetic or augmented data generation; results should be validated against gold-standard real-world clinical cohorts (e.g., NHANES).
3. **No Glycemic Predictors:** By methodological design, fasting glucose and HbA1c were excluded to prevent target leakage and allow rigorous assessment of non-glycemic factors.
