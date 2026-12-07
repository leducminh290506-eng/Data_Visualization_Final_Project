# Beyond Glucose: A Hybrid Statistical and Machine Learning Analysis of Clinical, Lifestyle, and Socioeconomic Factors Associated with Diabetes Status

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
![Tests: 33 passing](https://img.shields.io/badge/tests-33%20passing-brightgreen.svg)

## 1. Project Overview & Research Objectives

This project investigates the epidemiological and predictive relationships between demographic, lifestyle, socioeconomic, and **non-glycemic** clinical indicators with diabetes status (`diabetes_status`).

The research addresses three foundational questions:

* **RQ1 (Health Indicator Differences):** How do demographic, lifestyle, anthropometric, and cardiovascular indicators differ between individuals with and without diabetes?
* **RQ2 (Adjusted Factors Associated with Diabetes Status):** Which demographic, lifestyle, and non-glycemic clinical factors remain significantly associated with diabetes status after multivariable adjustment?
* **RQ3 (Predictive Value of Clinical Indicators):** Does incorporating non-glycemic clinical indicators improve diabetes classification compared with using demographic, socioeconomic, and lifestyle indicators alone?

> **Scientific Scope:** This is an academic research study designed to evaluate statistical associations and comparative predictive capacity. It is **not** a clinical diagnostic system. All inferential findings reflect *adjusted statistical associations*, not causal relationships.

---

## 2. Dataset Verification, Grouping & Leakage Safeguards

* **Source Archive (Included in Repo):** `diabetes_dataset.zip` (~30.3 MiB), containing `diabetes_large_dataset.csv` (~104.6 MiB). `diabetes_large_dataset.csv` is gitignored and is automatically extracted on first load by `load_csv(DATA_PATH)`.
* **Dimensions:** `100,000` observations × `209` attributes.
* **Target Missingness:** `2,020` records have missing target values (`NaN`) and are excluded from supervised modelling, leaving `97,980` usable records (`28.0%` positive diabetes prevalence; `70,573` non-diabetic, `27,407` diabetic).
* **Duplicate Rows:** `0` exact duplicate rows detected (`0.00%`).
* **Stratified Partitioning (70 / 15 / 15, `RANDOM_STATE = 42`):**
  - Training: `68,586` rows (prevalence `0.279722`)
  - Validation: `14,697` rows (prevalence `0.279717`)
  - Test (untouched until final evaluation): `14,697` rows (prevalence `0.279717`)

### Strict Leakage Prevention & Training-Only Filtering

Descriptive data quality auditing (`build_quality_report`) is separated from predictive feature eligibility (`feature_eligibility`). Predictive feature filtering, feature selection, and preprocessing are performed **strictly on the training partition (`train_df`)** after the 70/15/15 stratified split (`54` features excluded; `155` eligible).

| Category | Examples | Reason Excluded |
|---|---|---|
| Target & identifier columns | `diabetes_status`, `diabetes_type`, `patient_id`, `record_id` | Target variable or high-cardinality identifier |
| Excessive missingness (>40%) | `age_at_menopause` (`82.25%` missing in `train_df`) | Exceeds missingness threshold on training data |
| Direct glycemic biomarkers | `fasting_glucose_mg_dl`, `hba1c_percent`, `c_peptide_ng_ml`, `insulin_resistance_index` | Target-generating / direct diagnostic markers |
| Post-diagnosis treatments & monitoring | `insulin_use`, `metformin_use`, `sulfonylurea_use`, `continuous_glucose_monitor`, `self_management_score` | Downstream of diagnosis |
| Deterministic target-sum aggregate | `chronic_condition_count` | Exact algebraic sum of 7 binary comorbidities + `diabetes_status` ($R^2 = 1.0$) |
| Composite risk / post-diagnosis health scores | `physical_health_score`, `overall_health_score`, `quality_of_life_score`, `diabetes_risk_score`, `environmental_risk_score` | Directly encodes `diabetes_status` or derived disease risk |
| Complication flags & diabetes history | `diabetic_retinopathy`, `cardiovascular_complication`, `family_history_diabetes`, `prediabetes_history` | Downstream complications or conservative diabetes-term leakage policy |

### Feature Sets & Ambiguity Review

* **Feature Set A (`68` eligible features):** Strictly demographic, socioeconomic, geographic/environmental, and lifestyle/behavioural indicators (including dietary variables such as `fast_food_frequency`, `breakfast_frequency`, `sodium_mg_per_day`).
* **Feature Set B (`155` eligible features):** Superset containing **all 68 Feature Set A variables** plus **87 eligible non-glycemic clinical indicators** (anthropometrics, vitals, lipid/renal/hepatic/hematology labs, clinical diagnoses such as `obesity_diagnosis`, `hyperlipidemia`, `liver_disease`, `coronary_artery_disease`, and clinical treatments/utilization).
* **Unclassified Guard:** Any unrecognized variable is assigned to `unclassified_review` rather than silently defaulting into Feature Set A (`0` eligible unclassified columns in the current dataset).
* **Ambiguous Variables Flagged for Review (`feature_review_flags.csv`):** `12` clinical comorbidities, pharmacological treatments, and care-utilization variables (`kidney_disease_status`, `coronary_artery_disease`, `stroke_history`, `kidney_disease`, `blood_pressure_medication`, `statin_use`, `medication_adherence_percent`, `annual_checkup`, `doctor_visit_frequency`, `nutritionist_visits_per_year`, `hospitalization_history`, `emergency_visit_history`) are placed in Group B (never Group A) and explicitly tested in the sensitivity analysis (`run_sensitivity_analysis.py`).

---

## 3. Repository Architecture

```text
Data_Visualiztion_Final_Project/
├── diabetes_dataset.zip                 <- Tracked source archive (auto-extracted on first load)
├── diabetes_large_dataset.csv           <- [Gitignored] Extracted CSV (100,000 x 209)
├── run_full_research.py                 <- CANONICAL end-to-end pipeline (Phases 1–9)
├── run_sensitivity_analysis.py          <- RQ3 sensitivity check excluding 12 flagged features
├── generate_remaining_figures.py        <- Auxiliary helper for figures 07, 09–12 from cached rankings
├── build_all_notebooks.py               <- Script that generates the 7 notebooks below
├── run_analysis.py                      <- [DEPRECATED] Exits with redirect to run_full_research.py
├── requirements.txt                     <- All dependencies incl. shap, jupyter, pytest
├── pyproject.toml                       <- Package build metadata & pytest/pyright config
├── pyrightconfig.json
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_explainable_feature_selection.ipynb
│   ├── 05_logistic_regression_inference.ipynb
│   ├── 06_machine_learning_comparison.ipynb
│   └── 07_final_visualizations.ipynb
├── src/diabetes_project/
│   ├── __init__.py
│   ├── config.py                        <- Canonical paths and experiment constants
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py                 <- CSV loader with zip auto-extraction
│   │   └── validation.py                <- Quality report, duplicate check, grouping & leakage rules
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── statistics.py                <- Mann-Whitney + Cliff's delta (bootstrap CI), Chi-square/Fisher, BH FDR
│   │   ├── feature_selection.py         <- 5-fold CV permutation importance + TreeSHAP
│   │   └── logistic_analysis.py         <- Statsmodels logit + attrition tracking + VIF diagnostics
│   ├── modeling/
│   │   ├── __init__.py
│   │   └── pipeline.py                  <- sklearn pipelines + bootstrap & paired-diff CIs
│   └── visualization/
│       └── plots.py                     <- 12 publication figures (300 DPI)
├── tests/
│   ├── conftest.py
│   ├── test_full_pipeline.py
│   ├── test_sensitivity_analysis.py
│   └── test_validation.py
└── reports/
    ├── sensitivity_analysis/            <- Tracked RQ3 sensitivity outputs (5 CSVs + 1 PNG)
    ├── figures/                         <- [Gitignored] Generated by run_full_research.py (12 PNGs)
    └── tables/                          <- [Gitignored] Generated by run_full_research.py (19 CSVs + 1 JSON)
```

> **Note on Fresh Clones:** `diabetes_large_dataset.csv`, `reports/figures/*`, and `reports/tables/*` are excluded by `.gitignore`. You do **not** need to download the dataset separately (`diabetes_dataset.zip` is already in the repository), but you **must** run `run_full_research.py` to generate `reports/tables/` and `reports/figures/` before running `run_sensitivity_analysis.py` or the Jupyter notebooks.

---

## 4. Reproducing From a Fresh GitHub Clone

### Prerequisites
* **Git** and **Python 3.11+** (tested on Python 3.11.6)
* ~500 MB free disk space for the extracted CSV and Python packages

### Step 1: Clone the Repository
```powershell
git clone https://github.com/leducminh290506-eng/Data_Visualiztion_Final_Project.git
cd Data_Visualiztion_Final_Project
```

### Step 2: Switch to the Research Branch (`fix/targeted-research-fixes`)
The default branch (`main`) does not contain the final pipeline and fixes; check out `fix/targeted-research-fixes` before installing or running:
```powershell
git checkout fix/targeted-research-fixes
```

### Step 3: Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then re-run `.\.venv\Scripts\Activate.ps1`.)*

**macOS / Linux (bash/zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install Dependencies & Local Package
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Step 5: Verify Installation With the Automated Test Suite
```powershell
python -m pytest tests -v
```
*(If running outside a clean `.venv` on Windows and `pytest` fails with `ModuleNotFoundError: No module named 'platformdirs.pytest_plugin'`, pass `-p no:platformdirs`:)*
```powershell
python -m pytest tests -v -p no:platformdirs
```
Verified result: **33 passed** across `tests/test_full_pipeline.py`, `tests/test_sensitivity_analysis.py`, and `tests/test_validation.py`.

### Step 6: Run the Canonical Research Pipeline
```powershell
python run_full_research.py
```
* **Automatic extraction:** On first run, `load_csv(DATA_PATH)` extracts `diabetes_large_dataset.csv` from `diabetes_dataset.zip` automatically.
* **Expected runtime:** ~10–15 minutes on CPU for a fresh run (dominated by 200-replicate stratified bootstrap CIs for Cliff's $\delta$ across 155 features on $N = 97,980$, 5-fold CV permutation importance, TreeSHAP, and 1,000-replicate test-set bootstrap CIs).
* **Outputs generated:** `20` files in `reports/tables/` (`19` CSVs + `permutation_cache_meta.json`) and `12` 300-DPI PNG figures in `reports/figures/`.
* **Cache invalidation:** `permutation_importance_group_A.csv` and `permutation_importance_group_B.csv` are paired with SHA-256 signatures in `reports/tables/permutation_cache_meta.json`. Subsequent runs skip recomputing CV permutation importance unless the dataset file, candidate feature lists, model configuration, or CV/sampling parameters change.

### Step 7: Run the RQ3 Sensitivity Analysis (Optional Verification)
**Run only after Step 6**, because it validates against `reports/tables/feature_review_flags.csv`:
```powershell
python run_sensitivity_analysis.py
```
This regenerates all 6 files in `reports/sensitivity_analysis/` (`sensitivity_feature_sets.csv`, `sensitivity_flagged_features.csv`, `sensitivity_model_comparison.csv`, `sensitivity_paired_bootstrap.csv`, `sensitivity_summary.csv`, and `sensitivity_model_comparison.png`).

### Step 8: Explore the Interactive Research Notebooks
**Run only after Step 6**, as the notebooks load the generated CSVs and figures from `reports/tables/` and `reports/figures/`. Launch Jupyter Lab (or open the workspace in VS Code with the `.venv` interpreter selected):
```powershell
jupyter lab
```
Run notebooks in sequence:
1. `notebooks/01_data_understanding.ipynb` — Quality profiling and missing target handling.
2. `notebooks/02_exploratory_data_analysis.ipynb` — Group distributions and Spearman correlations.
3. `notebooks/03_statistical_analysis.ipynb` — Mann-Whitney U, Cliff's $\delta$ (95% CI), Chi-square/Fisher, and BH FDR correction.
4. `notebooks/04_explainable_feature_selection.ipynb` — 5-fold CV permutation importance, stability scores, and TreeSHAP.
5. `notebooks/05_logistic_regression_inference.ipynb` — Statsmodels multivariable logit, standardized ORs (95% CI), attrition, and VIFs.
6. `notebooks/06_machine_learning_comparison.ipynb` — Evaluation of LR-A, RF-A, LR-B, and RF-B on held-out test data.
7. `notebooks/07_final_visualizations.ipynb` — Complete visual gallery and research synthesis.

*(Note: `build_all_notebooks.py` regenerates the 7 `.ipynb` files; `generate_remaining_figures.py` is a legacy helper that fits on a 25k subsample using existing permutation rankings; `run_analysis.py` is deprecated and exits immediately.)*

---

## 5. Key Verified Scientific Findings

### RQ1: Health Indicator Differences (`reports/tables/group_comparisons.csv`)

All `155` eligible features were tested across the labelled cohort ($N = 97,980$; `93` significant after Benjamini-Hochberg FDR correction at $\alpha = 0.05$). Continuous variables report **median (IQR)** and **Cliff's delta** ($\delta$) with 200-replicate stratified bootstrap 95% CIs:

| Feature | Non-Diabetic Median (IQR) | Diabetic Median (IQR) | Cliff's $\delta$ [95% CI] | BH adj-$p$ |
|---|---|---|---|---|
| Mean Arterial Pressure (mmHg) | 91.30 (11.70) | 98.30 (12.00) | +0.418 [0.411, 0.425] | < 0.001 |
| BMI (kg/m²) | 26.79 (7.23) | 31.24 (8.42) | +0.412 [0.404, 0.420] | < 0.001 |
| Systolic BP (mmHg) | 121.00 (18.00) | 131.00 (18.00) | +0.403 [0.397, 0.410] | < 0.001 |
| Age (years) | 47.00 (20.00) | 55.00 (21.00) | +0.305 [0.297, 0.312] | < 0.001 |
| Triglycerides (mg/dL) | 154.60 (86.50) | 185.75 (89.30) | +0.260 [0.250, 0.267] | < 0.001 |

For categorical variables (Chi-square / Fisher's exact with expected cell-count verification; all top features passed expected cell checks), `cardiovascular_disease` ($V = 0.370$), `metabolic_syndrome` ($V = 0.362$), `bmi_category` ($V = 0.349$), `employment_status` ($V = 0.138$, $p_{\text{adj}} < 0.001$), and `marital_status` ($V = 0.086$, $p_{\text{adj}} < 0.001$) showed meaningful associations, whereas `education_level` ($V = 0.007$, $p_{\text{adj}} = 0.509$) and `urban_rural` ($V = 0.005$, $p_{\text{adj}} = 0.394$) showed negligible differences.

### RQ2: Multivariable Adjusted Associations (`reports/tables/logistic_regression_inference.csv`)

Fitted on the training partition only ($N_{\text{initial}} = 68,586$; `27,410` excluded via complete-case deletion for covariate missingness; $N_{\text{analysed}} = 41,176$; `converged = True`; McFadden Pseudo-$R^2 = 0.1866$; maximum $\text{VIF} = 5.31$). Continuous predictors were $z$-scored prior to fitting, so **Odds Ratios represent the multiplicative change in odds per 1-SD increase**:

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

### Sensitivity Analysis: Excluding 12 Review-Flagged Features (`reports/sensitivity_analysis/`)

To verify that the Set B gain is not driven by potential downstream sequelae or care-utilization confounding, `run_sensitivity_analysis.py` excludes all `12` review-flagged variables from Set B (`B-Restricted`: `143` candidate features -> `38` selected via CV permutation importance) and compares against Set A (`21` selected) and re-ordered primary Set B (`44` selected; the slight feature-count difference vs `run_full_research.py`'s `39` comes from grouping A features ahead of clinical features before Random Forest column subsampling):

| Model | Selected Features | ROC-AUC | PR-AUC | F1 | Specificity | Brier Score |
|---|---|---|---|---|---|---|
| **LR-B-Restricted** | 38 | 0.787 | 0.688 | 0.597 | 0.755 | 0.179 |
| **RF-B-Restricted** | 38 | 0.781 | 0.681 | 0.606 | 0.883 | 0.158 |

* **Robustness vs Set A (`B-Restricted − A`):** Both model families retain substantial, statistically supported gains with all 4 paired 95% CIs strictly above zero — **LR:** $\Delta\text{ROC-AUC} = +0.0831$ $[0.0755, 0.0903]$, $\Delta\text{PR-AUC} = +0.1790$ $[0.1661, 0.1917]$; **RF:** $\Delta\text{ROC-AUC} = +0.0842$ $[0.0751, 0.0919]$, $\Delta\text{PR-AUC} = +0.1854$ $[0.1705, 0.1993]$.
* **Impact of Removing Flagged Features (`B-Restricted − Primary B`):** Virtually unchanged ($\Delta\text{ROC-AUC} = +0.0019$ for LR, $+0.0004$ for RF; both 95% CIs include zero).

---

## 6. Metric & Methodology Reference

* **Mann-Whitney U & Cliff's Delta ($\delta$):** Rank-based nonparametric two-group test and its matched effect size ($\delta \in [-1, +1]$; $|\delta| < 0.147$ negligible, $< 0.33$ small, $< 0.474$ medium, $\ge 0.474$ large).
* **Chi-square / Fisher's Exact & Cramér's V:** Categorical independence test (falling back to Fisher's exact for 2×2 tables with expected count $< 5$) and normalized association strength ($0$ to $1$).
* **Benjamini-Hochberg (BH) Correction:** Controls the **False Discovery Rate (FDR)** — the expected proportion of false discoveries among rejected tests — *not* the family-wise error rate.
* **VIF (Variance Inflation Factor):** Quantifies multicollinearity in logistic regression ($\text{VIF} > 10$ severe, $5\text{--}10$ moderate).
* **ROC-AUC & PR-AUC:** Threshold-free discrimination metrics; PR-AUC is especially informative under the 28% class imbalance.
* **Precision, Recall, F1, Specificity:** Threshold-dependent metrics evaluated at the default `0.50` probability cutoff (threshold not tuned on test data).
* **Brier Score:** Mean squared error of predicted probabilities (lower indicates better calibration/accuracy; `0.0` is perfect).

---

## 7. Limitations & Scientific Integrity

1. **Cross-Sectional Structure:** Precludes longitudinal temporality and causal inference.
2. **Synthetic Data Considerations:** Deterministic relationships (e.g., `chronic_condition_count` formula) indicate synthetic generation; findings should be validated on real clinical cohorts (e.g., NHANES).
3. **Complete-Case Attrition in RQ2:** 40.0% of training rows (`27,410 / 68,586`) were dropped in complete-case multivariable logistic regression due to missing lab values.
4. **Baseline Hyperparameters & Default Threshold:** Random Forest uses documented baseline hyperparameters (`n_estimators=100`, `max_depth=15`, `min_samples_leaf=4`, `class_weight="balanced"`) without hyperparameter search, and classification uses the default `0.50` threshold.
