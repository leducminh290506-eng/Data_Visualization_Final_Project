# Beyond Glucose: A Hybrid Statistical and Machine Learning Analysis of Clinical, Lifestyle, and Socioeconomic Factors Associated with Diabetes Status

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 31 passing](https://img.shields.io/badge/tests-31%20passing-brightgreen.svg)]()

## 1. Project Overview & Research Objectives

This project investigates the epidemiological and predictive relationships between demographic, lifestyle, socioeconomic, and **non-glycemic** clinical indicators with diabetes status (`diabetes_status`).

The research addresses three foundational questions:

* **RQ1 (Health Indicator Differences):** How do demographic, lifestyle, anthropometric, and cardiovascular indicators differ between individuals with and without diabetes?
* **RQ2 (Adjusted Factors Associated with Diabetes Status):** Which demographic, lifestyle, and non-glycemic clinical factors remain significantly associated with diabetes status after multivariable adjustment?
* **RQ3 (Predictive Value of Clinical Indicators):** Does incorporating non-glycemic clinical indicators improve diabetes classification compared with using demographic, socioeconomic, and lifestyle indicators alone?

> **Scientific Scope:** This is an academic research study designed to evaluate statistical associations and comparative predictive capacity. It is **not** a clinical diagnostic system. All inferential findings reflect *adjusted statistical associations*, not causal relationships.

---

## 2. Dataset Verification, Grouping & Leakage Safeguards

* **Source:** Kaggle Diabetes Dataset (`diabetes_dataset.zip` containing `diabetes_large_dataset.csv`). When `load_csv(DATA_PATH)` runs on a fresh setup where the CSV has not yet been extracted, it automatically extracts `diabetes_large_dataset.csv` from `diabetes_dataset.zip`.
* **Dimensions:** 100,000 observations × 209 attributes.
* **Target Missingness:** 2,020 records have missing target values (`NaN`) and are excluded from supervised modelling, leaving 97,980 usable records (28.0% positive diabetes prevalence; 70,573 non-diabetic, 27,407 diabetic).
* **Duplicate Rows:** 0 exact duplicate rows detected (`0.00%`).
* **Stratified Partitioning (70 / 15 / 15):**
  - Training: `68,586` rows (prevalence `0.279722`)
  - Validation: `14,697` rows (prevalence `0.279717`)
  - Test (untouched until final evaluation): `14,697` rows (prevalence `0.279717`)

### Strict Leakage Prevention & Training-Only Filtering

Descriptive data quality auditing (`build_quality_report`) is separated from predictive feature eligibility (`feature_eligibility`). Predictive feature filtering, feature selection, and preprocessing are performed **strictly on the training partition (`train_df`)** after the 70/15/15 stratified split (`54` features excluded; `155` eligible).

| Category | Examples | Reason Excluded |
|---|---|---|
| Target & identifier columns | `diabetes_status`, `diabetes_type`, `patient_id`, `record_id` | Target or non-predictive identifier |
| Excessive missingness (>40%) | `age_at_menopause` | Exceeds missingness threshold on training data |
| Direct glycemic biomarkers | `fasting_glucose_mg_dl`, `hba1c_percent`, `c_peptide_ng_ml`, `insulin_resistance_index` | Target-generating / direct diagnostic markers |
| Post-diagnosis treatments & monitoring | `insulin_use`, `metformin_use`, `sulfonylurea_use`, `continuous_glucose_monitor` | Downstream of diagnosis |
| Deterministic target-sum aggregate | `chronic_condition_count` | Empirically verified exact algebraic sum of 7 binary conditions + `diabetes_status` ($R^2 = 1.0$) |
| Composite post-diagnosis / risk scores | `physical_health_score`, `overall_health_score`, `quality_of_life_score`, `diabetes_risk_score` | Directly encodes `diabetes_status` (e.g., `physical_health_score` $r = -0.578$) or derived disease risk |
| Complication flags & diabetes family history | `diabetic_retinopathy`, `cardiovascular_complication`, `family_history_diabetes` | Downstream complications or conservative leakage policy |

### Feature Sets & Ambiguity Review

* **Feature Set A (`68` eligible features):** Strictly demographic, socioeconomic, geographic/environmental, and lifestyle/behavioural indicators (including dietary variables such as `fast_food_frequency`, `breakfast_frequency`, `sodium_mg_per_day`).
* **Feature Set B (`155` eligible features):** Superset containing **all 68 Feature Set A variables** plus **87 eligible non-glycemic clinical indicators** (anthropometrics, vitals, lipid/renal/hepatic/hematology labs, clinical diagnoses such as `obesity_diagnosis`, `hyperlipidemia`, `liver_disease`, `coronary_artery_disease`, and clinical treatments/utilization).
* **Unclassified Guard:** Any unrecognized variable is assigned to `unclassified_review` rather than silently defaulting into Feature Set A (`0` unclassified columns in the current dataset).
* **Ambiguous Variables Flagged for Review (`feature_review_flags.csv`):** `12` clinical comorbidities and treatment/utilization variables (e.g., `coronary_artery_disease`, `stroke_history`, `kidney_disease`, `statin_use`, `blood_pressure_medication`, `hospitalization_history`, `emergency_visit_history`, `nutritionist_visits_per_year`) are placed in Group B (never Group A) and explicitly flagged for domain review because they may partially reflect downstream sequelae or confounding by indication.

---

## 3. Repository Architecture

```text
Final_Project/
├── diabetes_dataset.zip             <- Source archive (auto-extracted on first load)
├── diabetes_large_dataset.csv       <- Extracted CSV (100,000 x 209)
├── run_full_research.py             <- CANONICAL end-to-end pipeline
├── run_analysis.py                  <- [DEPRECATED] exits with redirect to run_full_research.py
├── requirements.txt                 <- All dependencies incl. shap, jupyter, pytest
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
│   ├── config.py                    <- Canonical paths and experiment constants
│   ├── data/
│   │   ├── load_data.py             <- CSV loader with zip auto-extraction
│   │   └── validation.py            <- Quality report, duplicate check, grouping & leakage rules
│   ├── analysis/
│   │   ├── statistics.py            <- Mann-Whitney + Cliff's delta (bootstrap CI), Chi-square/Fisher, BH FDR
│   │   ├── feature_selection.py     <- 5-fold CV permutation importance + TreeSHAP
│   │   └── logistic_analysis.py     <- Statsmodels logit + attrition tracking + VIF diagnostics
│   ├── modeling/
│   │   └── pipeline.py              <- sklearn pipelines + bootstrap & paired-diff CIs
│   └── visualization/
│       └── plots.py                 <- 12 publication figures (300 DPI)
├── tests/
│   ├── conftest.py
│   ├── test_full_pipeline.py
│   └── test_validation.py
└── reports/
    ├── figures/                     <- 12 PNG figures at 300 DPI
    └── tables/                      <- Auditable CSV summaries & cache metadata
```

---

## 4. Installation & Environment Setup (Windows PowerShell)

```powershell
# 1. Navigate to project root
cd d:\Final_Project

# 2. Create and activate a clean virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install all dependencies (includes pandas, scikit-learn, statsmodels, shap, jupyter, pytest)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Install local package in editable mode
python -m pip install -e .
```

> **Dataset setup:** Keeping `diabetes_dataset.zip` in the project root is sufficient — `load_csv(DATA_PATH)` automatically extracts `diabetes_large_dataset.csv` if it does not yet exist.

---

## 5. Reproducing All Results

### Running the Canonical Pipeline
```powershell
python .\run_full_research.py
```

This regenerates all audit CSVs in `reports/tables/` and all 12 figures in `reports/figures/`.

**Cache invalidation:** Permutation importance results (`permutation_importance_group_A.csv`, `permutation_importance_group_B.csv`) are paired with SHA-256 signatures in `reports/tables/permutation_cache_meta.json`. The cache is automatically invalidated and recomputed whenever the dataset file, candidate feature lists, model configuration, CV/sampling settings, or CSV schema change.

### Running the Automated Test Suite
```powershell
python -m pytest tests -v -p no:platformdirs
```
Verified result: **31 passed**.

### Interactive Research Notebooks
Run in sequence in Jupyter Lab or VS Code:
* `notebooks/01_data_understanding.ipynb` — Quality profiling and missing target handling.
* `notebooks/02_exploratory_data_analysis.ipynb` — Group distributions and Spearman correlations.
* `notebooks/03_statistical_analysis.ipynb` — Mann-Whitney U, Cliff's δ (95% CI), Chi-square/Fisher, and BH FDR correction.
* `notebooks/04_explainable_feature_selection.ipynb` — 5-fold CV permutation importance, stability scores, and TreeSHAP.
* `notebooks/05_logistic_regression_inference.ipynb` — Statsmodels multivariable logit, standardized ORs (95% CI), attrition, and VIFs.
* `notebooks/06_machine_learning_comparison.ipynb` — Evaluation of LR-A, RF-A, LR-B, and RF-B on held-out test data.
* `notebooks/07_final_visualizations.ipynb` — Complete visual gallery and research synthesis.

---

## 6. Key Verified Scientific Findings

### RQ1: Health Indicator Differences (`group_comparisons.csv`)

155 eligible features were tested across the labelled cohort ($N = 97,980$; 93 significant after Benjamini-Hochberg FDR correction at $\alpha = 0.05$). Continuous variables report **median (IQR)** and **Cliff's delta** ($\delta$) with 200-replicate stratified bootstrap 95% CIs:

| Feature | Non-Diabetic Median (IQR) | Diabetic Median (IQR) | Cliff's δ [95% CI] | BH adj-$p$ |
|---|---|---|---|---|
| Mean Arterial Pressure (mmHg) | 91.30 (11.70) | 98.30 (12.00) | +0.418 [0.411, 0.425] | < 0.001 |
| BMI (kg/m²) | 26.79 (7.23) | 31.24 (8.42) | +0.412 [0.404, 0.420] | < 0.001 |
| Systolic BP (mmHg) | 121.00 (18.00) | 131.00 (18.00) | +0.403 [0.397, 0.410] | < 0.001 |
| Age (years) | 47.00 (20.00) | 55.00 (21.00) | +0.305 [0.297, 0.312] | < 0.001 |
| Triglycerides (mg/dL) | 154.60 (86.50) | 185.75 (89.30) | +0.260 [0.250, 0.267] | < 0.001 |

For categorical variables (Chi-square / Fisher's exact with expected cell-count verification; all top features passed expected cell checks), `cardiovascular_disease` ($V = 0.370$), `metabolic_syndrome` ($V = 0.362$), `bmi_category` ($V = 0.349$), `employment_status` ($V = 0.138$, $p_{\text{adj}} < 0.001$), and `marital_status` ($V = 0.086$, $p_{\text{adj}} < 0.001$) showed meaningful associations, whereas `education_level` ($V = 0.007$, $p_{\text{adj}} = 0.509$) and `urban_rural` ($V = 0.005$, $p_{\text{adj}} = 0.394$) showed negligible differences.

### RQ2: Multivariable Adjusted Associations (`logistic_regression_inference.csv`)

Fitted on the training partition only ($N_{\text{initial}} = 68,586$; $27,410$ excluded via complete-case deletion for covariate missingness; $N_{\text{analysed}} = 41,176$; `converged = True`; McFadden Pseudo-$R^2 = 0.1866$; maximum $\text{VIF} = 5.31$). Continuous predictors were $z$-scored prior to fitting, so **Odds Ratios represent the multiplicative change in odds per 1-SD increase**:

| Covariate | Adjusted OR | 95% CI | $p$-value |
|---|---|---|---|
| Age (per 1 SD) | 1.56 | 1.50 – 1.63 | < 0.001 |
| BMI (per 1 SD) | 1.93 | 1.86 – 2.00 | < 0.001 |
| Systolic BP (per 1 SD) | 1.28 | 1.24 – 1.32 | < 0.001 |
| Triglycerides (per 1 SD) | 1.20 | 1.16 – 1.23 | < 0.001 |
| Sleep Hours (per 1 SD) | 0.92 | 0.90 – 0.94 | < 0.001 |

> **Interpretation:** All estimates reflect adjusted statistical associations within a cross-sectional cohort and do not support causal claims.

### Feature Selection & XAI (`permutation_importance_group_A.csv`, `permutation_importance_group_B.csv`)

5-fold CV permutation importance was computed on a **stratified 8,000-row training subsample**. Stability is defined as the proportion of CV folds with permutation importance $> 0$. Features satisfying `mean importance > 0` and `stability >= 0.8` were selected (`21` of `68` in Set A; `39` of `155` in Set B; fallback to all eligible features is enforced if none pass).

### RQ3: Predictive Value of Non-Glycemic Clinical Features (`model_comparison_test.csv`, `model_paired_differences_test.csv`)

Evaluated once on the untouched held-out test partition ($N = 14,697$) with 1,000-replicate bootstrap 95% CIs:

| Model | Features | ROC-AUC [95% CI] | PR-AUC [95% CI] | F1 | Specificity | Brier Score |
|---|---|---|---|---|---|---|
| **LR-A** (Demographic/Lifestyle) | 21 | 0.704 [0.693, 0.713] | 0.509 [0.492, 0.525] | 0.508 | 0.664 | 0.216 |
| **RF-A** (Demographic/Lifestyle) | 21 | 0.698 [0.688, 0.708] | 0.496 [0.479, 0.514] | 0.483 | 0.796 | 0.200 |
| **LR-B** (+ Non-Glycemic Clinical) | 39 | 0.786 [0.777, 0.795] | 0.685 [0.670, 0.697] | 0.599 | 0.773 | 0.177 |
| **RF-B** (+ Non-Glycemic Clinical) | 39 | 0.784 [0.775, 0.793] | 0.679 [0.666, 0.693] | 0.599 | 0.886 | 0.158 |

**Paired Bootstrap Differences (Set B − Set A):**
* **Logistic Regression (`LR-B − LR-A`):** $\Delta\text{ROC-AUC} = +0.0823$ (95% CI: $+0.0748$ to $+0.0900$); $\Delta\text{PR-AUC} = +0.1757$ (95% CI: $+0.1630$ to $+0.1884$).
* **Random Forest (`RF-B − RF-A`):** $\Delta\text{ROC-AUC} = +0.0862$ (95% CI: $+0.0774$ to $+0.0946$); $\Delta\text{PR-AUC} = +0.1835$ (95% CI: $+0.1690$ to $+0.1967$).

> **Discrepancy Note:** Earlier draft metrics (`0.919 / 0.994` in cached outputs and `0.793 / 0.797` in early draft text) were caused by (a) naive grouping defaulting clinical comorbidities/scores into Group A and (b) inclusion of `chronic_condition_count` (an exact linear sum containing `diabetes_status`, $R^2 = 1.0$) and `physical_health_score`. With strict leakage prevention and corrected feature grouping, Set A vs. Set B reflects genuine incremental value of non-glycemic clinical indicators.

---

## 7. Metric & Methodology Reference

* **Mann-Whitney U & Cliff's Delta ($\delta$):** Rank-based nonparametric two-group test and its matched effect size ($\delta \in [-1, +1]$; $|\delta| < 0.147$ negligible, $< 0.33$ small, $< 0.474$ medium, $\ge 0.474$ large).
* **Chi-square / Fisher's Exact & Cramér's V:** Categorical independence test (falling back to Fisher's exact for 2×2 tables with expected count $< 5$) and normalized association strength ($0$ to $1$).
* **Benjamini-Hochberg (BH) Correction:** Controls the **False Discovery Rate (FDR)** — the expected proportion of false discoveries among rejected tests — *not* the family-wise error rate.
* **VIF (Variance Inflation Factor):** Quantifies multicollinearity in logistic regression ($\text{VIF} > 10$ severe, $5\text{--}10$ moderate).
* **ROC-AUC & PR-AUC:** Threshold-free discrimination metrics; PR-AUC is especially informative under the 28% class imbalance.
* **Precision, Recall, F1, Specificity:** Threshold-dependent metrics evaluated at the default `0.50` probability cutoff (threshold not tuned on test data).
* **Brier Score:** Mean squared error of predicted probabilities (lower indicates better calibration/accuracy; `0.0` is perfect).

---

## 8. Limitations & Scientific Integrity

1. **Cross-Sectional Structure:** Precludes longitudinal temporality and causal inference.
2. **Synthetic Data Considerations:** Deterministic relationships (e.g., `chronic_condition_count` formula) indicate synthetic generation; findings should be validated on real clinical cohorts (e.g., NHANES).
3. **Complete-Case Attrition in RQ2:** 40.0% of training rows (`27,410 / 68,586`) were dropped in complete-case multivariable logistic regression due to missing lab values.
4. **Baseline Hyperparameters & Default Threshold:** Random Forest uses documented baseline hyperparameters (`n_estimators=100`, `max_depth=15`, `min_samples_leaf=4`, `class_weight="balanced"`) without hyperparameter search, and classification uses the default `0.50` threshold.
