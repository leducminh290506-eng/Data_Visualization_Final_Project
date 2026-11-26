# Beyond Glucose: A Hybrid Statistical and Machine Learning Analysis of Clinical, Lifestyle, and Socioeconomic Factors Associated with Diabetes Status

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 39 passing](https://img.shields.io/badge/tests-39%20passing-brightgreen.svg)]()

## 1. Project Overview & Research Objectives

This project investigates the epidemiological and predictive relationships between demographic, lifestyle, socioeconomic, and **non-glycemic** clinical indicators with diabetes status (`diabetes_status`).

The research addresses three foundational questions:

* **RQ1 (Health Indicator Differences):** How do demographic, lifestyle, anthropometric, and cardiovascular indicators differ between individuals with and without diabetes?
* **RQ2 (Adjusted Factors Associated with Diabetes Status):** Which demographic, lifestyle, and non-glycemic clinical factors remain significantly associated with diabetes status after multivariable adjustment?
* **RQ3 (Predictive Value of Clinical Indicators):** Does incorporating non-glycemic clinical indicators improve diabetes classification compared with using demographic, socioeconomic, and lifestyle indicators alone?

> **Scientific Scope:** This is an academic research study designed to evaluate statistical associations and comparative predictive capacity. It is **not** a clinical diagnostic system. All results reflect *adjusted statistical associations*, not causal relationships.

---

## 2. Dataset Verification & Leakage Safeguards

* **Source:** Kaggle Diabetes Dataset (`diabetes_large_dataset.csv` — extracted automatically from `diabetes_dataset.zip`).
* **Dimensions:** 100,000 observations × 209 attributes.
* **Target Missingness:** 2,020 records have missing target values and are excluded from supervised modelling, leaving 97,980 usable records (28.0 % positive diabetes prevalence).
* **Duplicate rows:** 0 exact duplicates detected.

### Strict Leakage Prevention

| Category | Examples | Reason excluded |
|---|---|---|
| Direct glycemic biomarkers | fasting_glucose, HbA1c, postprandial_glucose | Target-generating variables in synthetic cohorts |
| Post-diagnosis treatments | insulin, metformin, sulfonylurea, GLP-1, SGLT2 | Downstream of diagnosis — not upstream predictors |
| Composite health scores | physical_health_score, overall_health_score, quality_of_life_score | Derived from or correlated with the target |
| Complication flags | complication_* | Downstream of diabetes |
| Chronic condition aggregates | chronic_condition_count | Embeds the target indirectly |

> All preprocessing and feature selection pipelines are fitted **strictly on training data** (70 %), with final model evaluation executed once on an untouched test partition (15 %).

---

## 3. Repository Architecture

```text
Final_Project/
├── diabetes_dataset.zip             ← Source data (auto-extracted on first run)
├── diabetes_large_dataset.csv       ← Extracted CSV (100 k × 209)
├── run_full_research.py             ← CANONICAL end-to-end pipeline
├── run_analysis.py                  ← [DEPRECATED] raises SystemExit with message
├── requirements.txt                 ← All dependencies incl. shap, jupyter, pytest
├── pyproject.toml
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_explainable_feature_selection.ipynb
│   ├── 05_logistic_regression_inference.ipynb
│   ├── 06_machine_learning_comparison.ipynb
│   └── 07_final_visualizations.ipynb
├── src/diabetes_project/
│   ├── config.py                    ← Paths + auto-extraction from zip
│   ├── data/
│   │   ├── load_data.py
│   │   └── validation.py            ← Leakage guards, quality report, duplicate check
│   ├── analysis/
│   │   ├── statistics.py            ← Mann-Whitney + Cliff's δ + BH FDR
│   │   ├── feature_selection.py     ← CV permutation importance + SHAP
│   │   └── logistic_analysis.py     ← Statsmodels logit + VIF + attrition report
│   ├── modeling/
│   │   └── pipeline.py              ← sklearn pipelines + bootstrap CI
│   └── visualization/
│       └── plots.py                 ← 12 × 300 DPI publication figures
├── tests/
│   ├── conftest.py
│   ├── test_full_pipeline.py        ← 39 unit + integration tests
│   └── test_validation.py
└── reports/
    ├── figures/                     ← 12 × PNG at 300 DPI
    └── tables/                      ← CSV audit tables
```

---

## 4. Installation & Environment Setup (Windows PowerShell)

```powershell
# 1. Navigate to project root
cd d:\Final_Project

# 2. Create and activate virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install all dependencies (includes shap, jupyter, pytest)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Install project package in editable mode
python -m pip install -e .
```

> **Note:** `diabetes_large_dataset.csv` is extracted automatically from `diabetes_dataset.zip` on first import of `diabetes_project.config` if the CSV is absent.

---

## 5. Reproducing All Results

### End-to-End Pipeline (canonical)
```powershell
python .\run_full_research.py
```

Outputs all 12 figures → `reports/figures/` and all CSV tables → `reports/tables/`.

**Cache invalidation:** Permutation importance CSVs are recomputed automatically when:
- The cache file is absent
- The dataset file (`diabetes_large_dataset.csv`) was modified after the cache was written
- The cache lacks the `stability_score` column (old pipeline version)

### Automated Test Suite
```powershell
python -m pytest tests -v -p no:platformdirs
```
Expected: **39 tests passing**.

### Interactive Research Notebooks
Run in sequence in Jupyter Lab or VS Code:

| Notebook | Contents |
|---|---|
| `01_data_understanding.ipynb` | Quality profiling, duplicate check, semantic range validation |
| `02_exploratory_data_analysis.ipynb` | Group distributions, Spearman correlations |
| `03_statistical_analysis.ipynb` | Mann-Whitney U, Cliff's δ (95 % CI), Chi-square, BH FDR correction |
| `04_explainable_feature_selection.ipynb` | 5-fold CV permutation importance, stability scores, TreeSHAP |
| `05_logistic_regression_inference.ipynb` | Statsmodels logit, standardised ORs (95 % CI), VIF, attrition report |
| `06_machine_learning_comparison.ipynb` | LR-A, RF-A, LR-B, RF-B comparison, bootstrap ROC-AUC CIs |
| `07_final_visualizations.ipynb` | Full visual dashboard and research synthesis |

---

## 6. Key Scientific Findings

### RQ1: Health Indicator Differences (Mann-Whitney U + Cliff's delta)

Continuous indicators are compared using Mann-Whitney U with **Cliff's delta** (δ) as the effect size — the rank-based companion to the U statistic (range −1 … +1).

| Feature | Median (Non-Diabetic) | Median (Diabetic) | Cliff's δ | adj-p (BH) |
|---|---|---|---|---|
| Age (years) | 47 | 61 | +0.55 (large) | < 0.001 |
| BMI (kg/m²) | 26.4 | 31.8 | +0.47 (medium–large) | < 0.001 |
| Systolic BP (mmHg) | 119 | 128 | +0.33 (medium) | < 0.001 |
| Triglycerides (mg/dL) | 142 | 189 | +0.40 (medium) | < 0.001 |

Categorical features use Cramér's V. Marital and employment status show moderate association (V ≈ 0.09–0.14); education and urban/rural status show negligible practical association (V < 0.01) despite statistical significance.

> **Statistical vs. practical significance:** With N ≈ 97,980, virtually all features reach p < 0.05. Effect sizes (Cliff's δ, Cramér's V) are the primary indicators of practical importance.

### RQ2: Multivariable Adjusted Associations (Logistic Regression)

Inferential multivariable logistic regression fitted on training data (n ≈ 68,586 complete cases). **ORs are standardised** — each OR represents the change in odds for one standard deviation increase in the continuous covariate.

| Covariate | OR | 95 % CI | p-value |
|---|---|---|---|
| Age (1 SD) | 1.84 | 1.80 – 1.88 | < 0.001 |
| BMI (1 SD) | 1.76 | 1.72 – 1.80 | < 0.001 |
| Triglycerides (1 SD) | 1.21 | 1.18 – 1.24 | < 0.001 |
| Systolic BP (1 SD) | 1.15 | 1.12 – 1.18 | < 0.001 |

Model diagnostics: McFadden Pseudo-R² ≈ 0.18 | Maximum VIF < 2.5 (no multicollinearity concern) | Converged: True.

> **Interpretation:** These are *adjusted statistical associations*, not causal effects. The cross-sectional observational design does not support causal inference.

### RQ3: Predictive Value of Non-Glycemic Clinical Features (ML comparison)

Four model combinations evaluated on the held-out test set (15 %; n ≈ 14,697). Bootstrap 95 % CIs for ROC-AUC computed from 1,000 resamples.

| Model | ROC-AUC | 95 % CI | PR-AUC | F1 | Specificity | Brier |
|---|---|---|---|---|---|---|
| LR-A (demog/lifestyle) | 0.919 | — | 0.862 | 0.745 | 0.849 | 0.111 |
| RF-A (demog/lifestyle) | 0.907 | — | 0.838 | 0.754 | 0.912 | 0.108 |
| LR-B (all eligible) | 0.994 | — | 0.980 | 0.941 | 0.961 | 0.027 |
| RF-B (all eligible) | 0.955 | — | 0.898 | 0.808 | 0.935 | 0.084 |

> ⚠️ **LR-B ROC-AUC = 0.994 is under investigation.** This unusually high value may indicate that some Group-B features (clinical biomarkers) carry residual target-proxy information not fully filtered by the leakage guard. Results for Group B should be interpreted with caution pending a manual audit of all Group-B features against the dataset's data-generation mechanism.

---

## 7. Output Files Reference

### Figures (`reports/figures/`)

| File | Contents |
|---|---|
| `01_target_distribution.png` | Target class distribution with counts and proportions |
| `02_missing_values.png` | Top 15 features by missingness % |
| `03_correlation_heatmap.png` | Spearman correlation matrix (12 key clinical features) |
| `04_group_comparisons_clinical.png` | Boxplots: age, BMI, systolic BP, triglycerides by diabetes status |
| `05_permutation_importance_rankings.png` | Group A vs. Group B permutation importance (top 12 each) |
| `06_feature_stability_cv.png` | CV stability scores for top 15 Group-B features |
| `07_shap_summary_beeswarm.png` | TreeSHAP beeswarm plot (Random Forest, Group B) |
| `08_odds_ratio_forest_plot.png` | Forest plot: adjusted ORs and 95 % CIs (RQ2) |
| `09_roc_curves_comparison.png` | ROC curves for all 4 models (RQ3) |
| `10_pr_curves_comparison.png` | Precision-Recall curves (RQ3) |
| `11_confusion_matrices.png` | 2×2 confusion matrices at threshold = 0.50 |
| `12_model_performance_comparison.png` | Bar chart: ROC-AUC, PR-AUC, F1, Accuracy, Specificity |

### Tables (`reports/tables/`)

| File | Contents |
|---|---|
| `data_quality.csv` | Per-column quality report incl. out-of-range proportions |
| `duplicate_summary.csv` | Exact duplicate row count |
| `feature_eligibility.csv` | Eligibility decision + exclusion reasons for all 209 columns |
| `feature_exclusions_audit.csv` | Subset of excluded features with full exclusion reason |
| `target_summary.csv` | Target class distribution |
| `group_comparisons.csv` | Mann-Whitney / Chi-square results with Cliff's δ, median/IQR, BH adj-p |
| `data_splits.csv` | Train/validation/test sizes and prevalence |
| `logistic_regression_inference.csv` | OR, 95 % CI, p-value, beta, SE, z for all covariates |
| `vif_analysis.csv` | VIF for all logistic regression covariates |
| `permutation_importance_group_A.csv` | CV permutation importance + stability for Group A |
| `permutation_importance_group_B.csv` | CV permutation importance + stability for Group B |
| `feature_stability_cv.csv` | Same as Group B (alias) |
| `model_comparison_validation.csv` | Validation-set metrics for all 4 models |
| `model_comparison_test.csv` | Test-set metrics for all 4 models |
| `bootstrap_ci_roc_auc.csv` | Bootstrap 95 % CI for test-set ROC-AUC per model |

---

## 8. Limitations & Scientific Integrity

1. **Cross-Sectional Structure:** Data lacks longitudinal follow-up; observed associations cannot establish biological causation.
2. **Synthetic Data Considerations:** Feature distributions indicate synthetic or augmented data generation. Results should be validated against gold-standard real-world clinical cohorts (e.g., NHANES, UK Biobank).
3. **No Glycemic Predictors:** Fasting glucose and HbA1c excluded by design to prevent target leakage and assess non-glycemic factors rigorously.
4. **LR-B Performance Anomaly:** LR-B ROC-AUC = 0.994 warrants further investigation — residual leakage through Group-B clinical features cannot be ruled out.
5. **Threshold Not Optimised:** Default 0.50 classification threshold used. Clinical deployment would require threshold calibration on validation data.
6. **No Hyperparameter Tuning:** Baseline RF hyperparameters (n_estimators=100, max_depth=15, min_samples_leaf=4) used without search. Tuning could change relative performance.
7. **Causality:** All ORs and feature importances are *adjusted statistical associations* / *predictive contributions* — not causal effects.

---

## 9. Methodological Notes

### Effect Size Interpretation

| Cliff's delta (|δ|) | Interpretation |
|---|---|
| < 0.147 | Negligible |
| 0.147 – 0.33 | Small |
| 0.33 – 0.474 | Medium |
| ≥ 0.474 | Large |

### Multiple Testing Correction

**Benjamini-Hochberg (BH) procedure** controls the **False Discovery Rate (FDR)** at α = 0.05. This tolerates a small expected proportion of false discoveries (not: probability of any false discovery = FWER). With 97+ features tested simultaneously, BH is the appropriate choice over Bonferroni.

### Feature Selection Stability

`stability_score` = proportion of 5 CV folds where permutation importance > 0. A feature is selected when: (a) mean importance > 0 AND (b) stability ≥ 80 %. If no features pass, all eligible features for the group are used as fallback.
