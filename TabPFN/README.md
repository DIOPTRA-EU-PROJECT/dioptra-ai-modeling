# TabPFN Classification Pipeline

TabPFN-based classification pipeline for colorectal cancer stage prediction, comparing TabPFN and AutoTabPFN against Random Forest and XGBoost baselines across different feature sets and classification targets.

---

## Final Protein Datasets — Concentrations vs NetMFI (November 2026)

The final DIOPTRA protein release was benchmarked on its **15 named protein biomarkers only**. The same
subjects and proteins are provided in two measurement scales. Both were preprocessed by
`1b_Create_dataset_final.py`, which renames columns and z-scores each protein, into `Data/processed/`:

| Dataset | Source file (`Data/protein_files_final/`) | Processed file | Subjects | Proteins |
|---------|-------------------------------------------|----------------|----------|----------|
| **Concentrations** | `Protein Dataset DIOPTRA - Concentrations.csv` | `data_protein_concentrations.csv` | 1,656 | 15 |
| **NetMFI** | `Protein Dataset DIOPTRA - NetMFI.csv` | `data_protein_netmfi.csv` | 1,656 | 15 |

Proteins: IL8, GDF15, IL1B, BAX, EPO, CYFRA21_1, CEA, FGL1, GH1, FATP4, S100A9, INSL5, RAPGEF2, MMP1, AGR2.

The experiment grid is **{binary, 4-class} × {Concentrations, NetMFI}** = 4 cells. The 2 binary cells were
also rerun **with class balancing** (`--balance`), giving 6 runs in total. Each run benchmarks TabPFN /
RandomForest / XGBoost / SVM with 5-fold stratified CV. Results below are **mean ± std**; the **best
value per metric is bolded**. For comparison with the original dataset (39 proteins, 314 subjects), see the
*Protein only* tables in [6. Results](#6-results).

**Class balancing (`--balance`):** TabPFN `balance_probabilities=True`; RandomForest and SVM
`class_weight="balanced"`; XGBoost `scale_pos_weight` = n(Healthy) / n(Not Healthy) (binary only).
Without the flag, models are configured exactly as in the other experiments.

### Reproduce

```bash
# from the project root (dioptra-ai-modeling/)

# 4-class and binary, per dataset
python TabPFN.py --variables protein --data_path Data/processed/data_protein_concentrations.csv --classes 4 --save_fig --output_path TabPFN/final_concentrations
python TabPFN.py --variables protein --data_path Data/processed/data_protein_concentrations.csv --classes 2 --save_fig --output_path TabPFN/final_concentrations
python TabPFN.py --variables protein --data_path Data/processed/data_protein_netmfi.csv --classes 4 --save_fig --output_path TabPFN/final_netmfi
python TabPFN.py --variables protein --data_path Data/processed/data_protein_netmfi.csv --classes 2 --save_fig --output_path TabPFN/final_netmfi

# binary with class balancing
python TabPFN.py --variables protein --data_path Data/processed/data_protein_concentrations.csv --classes 2 --balance --save_fig --output_path TabPFN/final_concentrations_balanced
python TabPFN.py --variables protein --data_path Data/processed/data_protein_netmfi.csv --classes 2 --balance --save_fig --output_path TabPFN/final_netmfi_balanced

# cross-dataset comparison table (original vs Concentrations vs NetMFI)
python TabPFN/compare_results.py
```

Figures and `results.txt` are written to `TabPFN/final_<dataset>[_balanced]/<binary|multiclass>/protein/`.
The cross-dataset table is written to `TabPFN/comparison_tables.md`. These runs were executed on the ESAT GPU
cluster. Launch scripts and logs are in `TabPFN/final_run_esat/`.

### Class imbalance

| Dataset | Healthy | NAA | AA | CRC | Total | 4-class ratio (max/min) | Healthy / Not-Healthy | Binary ratio |
|---------|---------|-----|----|-----|-------|-------------------------|-----------------------|--------------|
| **Concentrations / NetMFI** | 454 (27.4%) | 375 (22.6%) | 436 (26.3%) | 391 (23.6%) | 1,656 | 1.21 | 454 / 1,202 | 2.65 |

The 4-class split is nearly balanced, but the binary split is not. Without balancing, the binary models mostly
predict the majority class "Not Healthy".

### Binary Classification (Healthy vs. Not Healthy)

#### Concentrations — 1,656 subjects, 15 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | **0.639 ± 0.029** | 0.501 ± 0.003 | 0.724 ± 0.006 | 0.994 ± 0.010 | 0.726 ± 0.001 | 0.839 ± 0.004 |
| RandomForest | 0.613 ± 0.026 | 0.526 ± 0.013 | 0.717 ± 0.008 | 0.948 ± 0.004 | 0.737 ± 0.006 | 0.829 ± 0.005 |
| XGBoost | 0.597 ± 0.022 | **0.537 ± 0.006** | 0.685 ± 0.007 | 0.864 ± 0.017 | **0.743 ± 0.002** | 0.799 ± 0.007 |
| SVM | 0.453 ± 0.042 | 0.500 ± 0.001 | **0.725 ± 0.002** | **0.999 ± 0.002** | 0.726 ± 0.001 | **0.841 ± 0.001** |

#### Concentrations, class-balanced — 1,656 subjects, 15 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | **0.639 ± 0.029** | **0.603 ± 0.030** | 0.614 ± 0.025 | 0.628 ± 0.036 | **0.798 ± 0.022** | 0.702 ± 0.023 |
| RandomForest | 0.609 ± 0.019 | 0.528 ± 0.013 | **0.725 ± 0.012** | **0.965 ± 0.011** | 0.737 ± 0.006 | **0.836 ± 0.007** |
| XGBoost | 0.592 ± 0.020 | 0.541 ± 0.021 | 0.656 ± 0.018 | 0.795 ± 0.015 | 0.747 ± 0.011 | 0.770 ± 0.012 |
| SVM | 0.601 ± 0.027 | 0.572 ± 0.030 | 0.530 ± 0.021 | 0.478 ± 0.014 | 0.792 ± 0.028 | 0.596 ± 0.017 |

#### NetMFI — 1,656 subjects, 15 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | **0.651 ± 0.034** | 0.527 ± 0.006 | 0.723 ± 0.013 | 0.961 ± 0.024 | 0.737 ± 0.003 | 0.834 ± 0.010 |
| RandomForest | 0.623 ± 0.031 | 0.527 ± 0.017 | 0.714 ± 0.015 | 0.941 ± 0.021 | 0.737 ± 0.007 | 0.827 ± 0.010 |
| XGBoost | 0.619 ± 0.044 | **0.553 ± 0.018** | 0.693 ± 0.015 | 0.862 ± 0.019 | **0.751 ± 0.008** | 0.803 ± 0.011 |
| SVM | 0.500 ± 0.095 | 0.499 ± 0.001 | **0.725 ± 0.002** | **0.998 ± 0.002** | 0.726 ± 0.001 | **0.840 ± 0.002** |

#### NetMFI, class-balanced — 1,656 subjects, 15 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | **0.651 ± 0.034** | **0.597 ± 0.027** | 0.613 ± 0.024 | 0.632 ± 0.040 | 0.793 ± 0.020 | 0.703 ± 0.025 |
| RandomForest | 0.629 ± 0.046 | 0.510 ± 0.018 | **0.712 ± 0.014** | **0.957 ± 0.012** | 0.730 ± 0.008 | **0.828 ± 0.008** |
| XGBoost | 0.615 ± 0.045 | 0.572 ± 0.030 | 0.681 ± 0.024 | 0.813 ± 0.022 | 0.763 ± 0.015 | 0.787 ± 0.017 |
| SVM | 0.618 ± 0.038 | 0.594 ± 0.033 | 0.570 ± 0.023 | 0.541 ± 0.027 | **0.804 ± 0.030** | 0.646 ± 0.020 |

### Multiclass Classification (Healthy / NAA / AA / CRC)

#### Concentrations — 1,656 subjects, 15 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | **0.617 ± 0.019** | 0.347 ± 0.019 | **0.358 ± 0.020** | 0.347 ± 0.019 | 0.261 ± 0.011 | 0.291 ± 0.012 |
| RandomForest | 0.607 ± 0.015 | **0.351 ± 0.016** | 0.353 ± 0.015 | **0.351 ± 0.016** | **0.350 ± 0.012** | **0.346 ± 0.015** |
| XGBoost | 0.591 ± 0.020 | 0.321 ± 0.028 | 0.322 ± 0.027 | 0.321 ± 0.028 | 0.321 ± 0.025 | 0.319 ± 0.026 |
| SVM | 0.590 ± 0.012 | 0.318 ± 0.023 | 0.335 ± 0.023 | 0.318 ± 0.023 | 0.264 ± 0.017 | 0.270 ± 0.022 |

#### NetMFI — 1,656 subjects, 15 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | **0.634 ± 0.018** | **0.365 ± 0.025** | **0.377 ± 0.026** | **0.365 ± 0.025** | 0.283 ± 0.018 | 0.313 ± 0.020 |
| RandomForest | 0.618 ± 0.025 | 0.364 ± 0.024 | 0.368 ± 0.024 | 0.364 ± 0.024 | **0.364 ± 0.028** | **0.358 ± 0.026** |
| XGBoost | 0.600 ± 0.021 | 0.342 ± 0.032 | 0.344 ± 0.032 | 0.342 ± 0.032 | 0.340 ± 0.031 | 0.340 ± 0.031 |
| SVM | 0.607 ± 0.014 | 0.351 ± 0.019 | 0.365 ± 0.020 | 0.351 ± 0.019 | 0.296 ± 0.017 | 0.309 ± 0.018 |

**Takeaways.**
- **NetMFI vs Concentrations:** NetMFI is consistently, but only slightly, better than Concentrations, by
  about 0.01–0.02 ROC-AUC for every model and both targets. Since subjects and proteins are identical, this
  is purely a measurement-scale effect.
- **Against the original dataset:** both final datasets score below the original 39-protein / 314-subject
  data (see [6. Results](#6-results)). In the 4-class task they lose about 0.04–0.05 ROC-AUC (best 0.634 vs
  0.669). The larger cohort makes the estimates much more stable, though: std is about ±0.02–0.03 vs up to ±0.15.
- **Best model:** TabPFN has the best ROC-AUC on every cell, with RandomForest a close second.
- **Binary task without balancing:** models collapse toward "Not Healthy" (TabPFN recall 0.96–0.99, balanced
  accuracy 0.50–0.53), and SVM is degenerate.
- **Binary task with balancing:** TabPFN's balanced accuracy rises to about 0.60, and SVM becomes competitive
  (ROC-AUC 0.60–0.62). TabPFN's ROC-AUC is unchanged, because rescaling its probabilities does not change how
  subjects are ranked. RandomForest barely responds to class weights.
- **Overall:** the signal from these 15 proteins alone is weak. ROC-AUC peaks at about 0.65 for binary and
  0.63 for 4-class.

---

## Overview

Benchmarks four classifiers using stratified k-fold cross-validation on three feature configurations:

- **risk**: Patient demographics only (enrollment age, smoking years, sex)
- **protein**: 45 protein biomarkers only
- **all**: Combined risk factors + protein biomarkers (141 matched subjects)

Each configuration supports two classification targets:

- **multiclass** (4 classes): Healthy / Adenoma / Advanced Adenoma / CRC
- **binary**: Healthy vs. Not Healthy

---

## Models

| Model | Description |
|-------|-------------|
| TabPFN | Transformer-based in-context learner for tabular data |
| AutoTabPFN | AutoML wrapper around TabPFN (post-hoc ensembling) |
| RandomForest | Scikit-learn ensemble baseline |
| XGBoost | Gradient boosting baseline |

---

## Metrics

| Mode | Metrics |
|------|---------|
| Multiclass | ROC-AUC (OvR macro), Balanced Accuracy, Accuracy, Recall (macro), Precision (macro), F1 (macro) |
| Binary | ROC-AUC, Balanced Accuracy, Accuracy, Recall, Precision, F1 |

---

## Output Structure

Results are saved under separate folders per configuration:

```
TabPFN/
├── binary/
│   ├── all/
│   ├── risk/
│   └── protein/
└── multiclass/
    ├── all/
    ├── risk/
    └── protein/
```

Each folder contains (when `--save_fig` is used):

- `model_comparison_grouped.png` — grouped bar chart of all metrics across models
- `model_comparison_subplots.png` — per-metric subplot grid with best-score reference lines
- `feature_importance_rf_<feature>.png` — Random Forest feature importances with highlighted feature
- `<metric>_vs_training_size.png` — performance vs. training data size curves (if `--compare_data_use`)

---

## Usage

```bash
python TabPFN.py [OPTIONS]
```

Note: The first time you run the code you will be prompted to enter a token. There will be instructions on how to obtain it according to the policy of TabFPN developers. The token will not have an expiration date and can be reused. 

### Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--data_path` | str | `Data/processed/data.csv` | Path to input CSV |
| `--output_path` | str | `TabPFN` | Root output directory |
| `--classes` | int | `4` | `4` = multiclass, `2` = binary (Healthy vs. Not Healthy) |
| `--variables` | str | `all` | Feature set: `all`, `risk`, or `protein` |
| `--cv` | int | `5` | Number of cross-validation folds |
| `--highlight_feature` | str | `enrollment_age` | Feature to highlight in the RF importance plot |
| `--save_fig` | flag | off | Save figures to the output folder |
| `--compare_data_use` | flag | off | Run training-size vs. performance curves (slow) |

### Examples

```bash
# Multiclass, all features, save figures
python TabPFN.py --classes 4 --variables all --save_fig

# Binary, protein only, highlight a specific biomarker
python TabPFN.py --classes 2 --variables protein --highlight_feature AB73 --save_fig

# Risk factors only, 10-fold CV, include data-use curves
python TabPFN.py --variables risk --cv 10 --save_fig --compare_data_use

# All combinations, custom data path
python TabPFN.py --data_path Data/processed/data.csv --classes 2 --variables all --save_fig
```

---

## Pipeline Steps

### 1. Data Loading

Loads the full 314-row dataset, then filters based on `--variables`:

| Mode | Rows | Features |
|------|------|----------|
| `protein` | up to 314 (labeled rows) | 45 protein biomarkers |
| `risk` | 141 | enrollment_age, smoking_years, sex |
| `all` | 141 | 45 proteins + 3 risk factors |

### 2. Cross-Validation (`run_cv`)

Runs `cross_validate` with stratified k-fold across all four models. Returns a DataFrame of mean scores per metric.

### 3. Results Plotting (`plot_results`)

Produces two figures:
- Grouped bar chart (all metrics, all models)
- 2×3 subplot grid (one panel per metric, with a dotted line marking the best score)

### 4. Feature Importance (`get_importance_rf`)

Fits a Random Forest on the full dataset and plots feature importances as a horizontal bar chart. The `--highlight_feature` is coloured in red with its rank annotated.

### 5. Training-Size Curves (`compare_data_use`) — optional

Sweeps 20 training-size fractions from 5% to 100% and plots cross-validated score vs. data used, separately for ROC-AUC and Balanced Accuracy. Enabled with `--compare_data_use`.

---

## 6. Results

All values are **mean ± std** across 5-fold stratified cross-validation.

### Binary Classification (Healthy vs. Not Healthy)

#### All variables (risk + protein) — 141 subjects

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|-------|---------|-------------|----------|--------|-----------|-----|
| TabPFN       | 0.648 ± 0.073 | 0.603 ± 0.059 | 0.638 ± 0.059 | 0.884 ± 0.105 | 0.625 ± 0.043 | 0.730 ± 0.054 |
| RandomForest | 0.628 ± 0.089 | 0.564 ± 0.043 | 0.582 ± 0.039 | 0.679 ± 0.179 | 0.629 ± 0.055 | 0.632 ± 0.093 |
| XGBoost      | 0.604 ± 0.103 | 0.535 ± 0.099 | 0.554 ± 0.105 | 0.665 ± 0.237 | 0.572 ± 0.116 | 0.602 ± 0.174 |
| SVM          | 0.565 ± 0.098 | 0.500 ± 0.000 | 0.560 ± 0.014 | 1.000 ± 0.000 | 0.560 ± 0.014 | 0.718 ± 0.012 |

#### Risk only — 141 subjects

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|-------|---------|-------------|----------|--------|-----------|-----|
| TabPFN       | 0.469 ± 0.111 | 0.500 ± 0.000 | 0.560 ± 0.014 | 1.000 ± 0.000 | 0.560 ± 0.014 | 0.718 ± 0.012 |
| RandomForest | 0.376 ± 0.056 | 0.396 ± 0.051 | 0.411 ± 0.048 | 0.532 ± 0.028 | 0.480 ± 0.045 | 0.503 ± 0.029 |
| XGBoost      | 0.424 ± 0.092 | 0.447 ± 0.034 | 0.461 ± 0.029 | 0.569 ± 0.085 | 0.519 ± 0.032 | 0.539 ± 0.041 |
| SVM          | 0.567 ± 0.047 | 0.500 ± 0.000 | 0.560 ± 0.014 | 1.000 ± 0.000 | 0.560 ± 0.014 | 0.718 ± 0.012 |

#### Protein only — 314 labeled subjects

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|-------|---------|-------------|----------|--------|-----------|-----|
| TabPFN       | 0.680 ± 0.155 | 0.537 ± 0.047 | 0.688 ± 0.059 | 0.901 ± 0.084 | 0.724 ± 0.028 | 0.801 ± 0.045 |
| RandomForest | 0.656 ± 0.123 | 0.584 ± 0.025 | 0.726 ± 0.032 | 0.928 ± 0.041 | 0.746 ± 0.018 | 0.827 ± 0.023 |
| XGBoost      | 0.593 ± 0.106 | 0.543 ± 0.044 | 0.659 ± 0.056 | 0.824 ± 0.085 | 0.729 ± 0.031 | 0.772 ± 0.045 |
| SVM          | 0.652 ± 0.100 | 0.521 ± 0.030 | 0.688 ± 0.040 | 0.923 ± 0.070 | 0.717 ± 0.020 | 0.806 ± 0.032 |

---

### Multiclass Classification (Healthy / Adenoma / Advanced Adenoma / CRC)

#### All variables (risk + protein) — 141 subjects

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|-------|--------------|-------------|----------|----------------|-------------------|-----------|
| TabPFN       | 0.567 ± 0.064 | 0.243 ± 0.014 | 0.419 ± 0.040 | 0.243 ± 0.014 | 0.116 ± 0.012 | 0.156 ± 0.008 |
| RandomForest | 0.580 ± 0.082 | 0.261 ± 0.015 | 0.412 ± 0.033 | 0.261 ± 0.015 | 0.207 ± 0.060 | 0.211 ± 0.035 |
| XGBoost      | 0.560 ± 0.051 | 0.292 ± 0.064 | 0.398 ± 0.089 | 0.292 ± 0.064 | 0.281 ± 0.058 | 0.272 ± 0.057 |
| SVM          | 0.504 ± 0.053 | 0.250 ± 0.000 | 0.440 ± 0.014 | 0.250 ± 0.000 | 0.110 ± 0.004 | 0.153 ± 0.003 |

#### Risk only — 141 subjects

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|-------|--------------|-------------|----------|----------------|-------------------|-----------|
| TabPFN       | 0.509 ± 0.052 | 0.246 ± 0.008 | 0.433 ± 0.024 | 0.246 ± 0.008 | 0.109 ± 0.005 | 0.151 ± 0.006 |
| RandomForest | 0.492 ± 0.042 | 0.196 ± 0.039 | 0.263 ± 0.054 | 0.196 ± 0.039 | 0.191 ± 0.035 | 0.192 ± 0.036 |
| XGBoost      | 0.501 ± 0.049 | 0.229 ± 0.075 | 0.277 ± 0.083 | 0.229 ± 0.075 | 0.210 ± 0.049 | 0.214 ± 0.058 |
| SVM          | 0.522 ± 0.039 | 0.250 ± 0.000 | 0.440 ± 0.014 | 0.250 ± 0.000 | 0.110 ± 0.004 | 0.153 ± 0.003 |

#### Protein only — 314 labeled subjects

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---------------|---------------|--------------|----------|----------------|-------------------|------------|
| TabPFN        | 0.669 ± 0.031 | 0.416 ± 0.042 | 0.433 ± 0.049 | 0.416 ± 0.042 | 0.341 ± 0.028 | 0.358 ± 0.041 |
| RandomForest  | 0.657 ± 0.029 | 0.430 ± 0.033 | 0.446 ± 0.035 | 0.430 ± 0.033 | 0.436 ± 0.044 | 0.410 ± 0.031 |
| XGBoost       | 0.625 ± 0.036 | 0.367 ± 0.044 | 0.372 ± 0.040 | 0.367 ± 0.044 | 0.364 ± 0.063 | 0.359 ± 0.049 |
| SVM           | 0.634 ± 0.045 | 0.389 ± 0.052 | 0.411 ± 0.055 | 0.389 ± 0.052 | 0.400 ± 0.058 | 0.363 ± 0.040 |

---

## Prospective Cohort Experiments

Two additional prospective cohorts were benchmarked on their **risk factors only** and on those
risk factors **matched by `dioptra_id`** with the 39 protein biomarkers from
`Data/processed/data.csv`. Source files live in `Data/raw/`:

| Cohort | File | Subjects | Risk factors |
|--------|------|----------|--------------|
| **199** | `prospective_199_mutual_rows_with_pao_9_columns (2).xlsx` | 199 | 7 (`enrollment_age`, `sex`, `fruits_vegetables_consumption`, `residence_type`, `sitting_daily_hours`, `smoking_years`, `work_type_office`) |
| **226** | `prospective_226_mutual_rows_with_pao_8_columns (2).xlsx` | 226 | 6 (same as above minus `work_type_office`) |

Cohort 199 is a strict subset of cohort 226. The label is `dioptra_group_diagnosis`, mapped as
`1→Healthy, 2→NAA, 3→AA, 4→CRC`. All 199/226 ids are present in the protein table, and every matched
row has complete protein data (no rows dropped in the join).

The experiment grid is **{binary, 4-class} × {cohort 199, cohort 226} × {risk-only, matched}** = 8 cells,
each benchmarking TabPFN / RandomForest / XGBoost / SVM with 5-fold stratified CV. Results below are
**mean ± std**; the **best value per metric is bolded**.

### Reproduce

```bash
# from the project root (dioptra-ai-modeling/)

# class-imbalance report + figures for both cohorts
python TabPFN/class_imbalance.py

# full 8-cell grid, saving every figure
python TabPFN/run_prospective.py --save_fig

# a single cell (e.g. cohort 199, matched features, binary target)
python TabPFN/run_prospective.py --cohort 199 --variables matched --classes 2 --save_fig
```

Figures (grouped bar chart, per-metric subplots, RF feature importance) and `results.csv`/`results.txt`
are written to `TabPFN/prospective/<cohort>/<variables>/<binary|multiclass>/`. A combined markdown block
is written to `TabPFN/prospective/results_tables.md`, and the imbalance report to
`TabPFN/prospective/class_imbalance/`.

### Class imbalance

Produced by `TabPFN/class_imbalance.py` (bar charts saved under
`TabPFN/prospective/class_imbalance/`):

| Cohort | Healthy | NAA | AA | CRC | Total | 4-class ratio (max/min) | Healthy / Not-Healthy | Binary ratio |
|--------|---------|-----|----|-----|-------|-------------------------|-----------------------|--------------|
| **199** | 71 (35.7%) | 59 (29.6%) | 49 (24.6%) | 20 (10.1%) | 199 | 3.55 | 71 / 128 | 1.80 |
| **226** | 74 (32.7%) | 66 (29.2%) | 58 (25.7%) | 28 (12.4%) | 226 | 2.64 | 74 / 152 | 2.05 |

> **Label integrity note.** Rows are matched on `dioptra_id`, and each prospective label was
> cross-checked against the protein table's `Group`. One id — **`CP16-00049`** — disagrees
> (prospective = **NAA**, protein table = **CRC**). The prospective label is kept for these
> experiments (the cohort under study), and the disagreement is flagged by `class_imbalance.py`.

### Binary Classification (Healthy vs. Not Healthy)

#### Cohort 199 — risk only — 199 subjects, 7 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | 0.475 ± 0.055 | **0.500 ± 0.000** | **0.643 ± 0.010** | **1.000 ± 0.000** | **0.643 ± 0.010** | **0.783 ± 0.007** |
| RandomForest | 0.455 ± 0.100 | 0.434 ± 0.052 | 0.522 ± 0.045 | 0.743 ± 0.056 | 0.605 ± 0.025 | 0.666 ± 0.033 |
| XGBoost | 0.448 ± 0.057 | 0.414 ± 0.074 | 0.472 ± 0.067 | 0.617 ± 0.049 | 0.585 ± 0.050 | 0.600 ± 0.049 |
| SVM | **0.575 ± 0.087** | **0.500 ± 0.000** | **0.643 ± 0.010** | **1.000 ± 0.000** | **0.643 ± 0.010** | **0.783 ± 0.007** |

#### Cohort 199 — matched (risk + protein) — 199 subjects, 46 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | 0.603 ± 0.089 | 0.524 ± 0.022 | 0.638 ± 0.024 | 0.921 ± 0.091 | 0.656 ± 0.010 | 0.764 ± 0.031 |
| RandomForest | 0.608 ± 0.119 | 0.551 ± 0.024 | **0.648 ± 0.029** | 0.890 ± 0.053 | 0.670 ± 0.014 | 0.764 ± 0.026 |
| XGBoost | 0.571 ± 0.067 | **0.560 ± 0.063** | 0.628 ± 0.061 | 0.796 ± 0.054 | **0.679 ± 0.040** | 0.733 ± 0.046 |
| SVM | **0.616 ± 0.056** | 0.500 ± 0.000 | 0.643 ± 0.010 | **1.000 ± 0.000** | 0.643 ± 0.010 | **0.783 ± 0.007** |

#### Cohort 226 — risk only — 226 subjects, 6 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | 0.454 ± 0.068 | **0.500 ± 0.000** | **0.673 ± 0.009** | **1.000 ± 0.000** | **0.673 ± 0.009** | **0.804 ± 0.006** |
| RandomForest | 0.477 ± 0.052 | 0.485 ± 0.048 | 0.593 ± 0.049 | 0.796 ± 0.079 | 0.665 ± 0.030 | 0.723 ± 0.041 |
| XGBoost | 0.441 ± 0.067 | 0.469 ± 0.046 | 0.558 ± 0.047 | 0.723 ± 0.077 | 0.655 ± 0.029 | 0.686 ± 0.044 |
| SVM | **0.518 ± 0.059** | **0.500 ± 0.000** | **0.673 ± 0.009** | **1.000 ± 0.000** | **0.673 ± 0.009** | **0.804 ± 0.006** |

#### Cohort 226 — matched (risk + protein) — 226 subjects, 45 features

| Model | ROC-AUC | Balanced Acc | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| TabPFN | 0.638 ± 0.068 | 0.554 ± 0.050 | 0.690 ± 0.042 | 0.947 ± 0.062 | 0.699 ± 0.023 | 0.804 ± 0.030 |
| RandomForest | **0.676 ± 0.119** | **0.589 ± 0.051** | **0.699 ± 0.051** | 0.909 ± 0.062 | **0.718 ± 0.023** | 0.802 ± 0.037 |
| XGBoost | 0.596 ± 0.061 | 0.540 ± 0.063 | 0.624 ± 0.061 | 0.784 ± 0.076 | 0.695 ± 0.031 | 0.736 ± 0.048 |
| SVM | 0.626 ± 0.069 | 0.500 ± 0.000 | 0.673 ± 0.009 | **1.000 ± 0.000** | 0.673 ± 0.009 | **0.804 ± 0.006** |

### Multiclass Classification (Healthy / NAA / AA / CRC)

#### Cohort 199 — risk only — 199 subjects, 7 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | 0.476 ± 0.052 | 0.251 ± 0.013 | 0.357 ± 0.023 | 0.251 ± 0.013 | 0.139 ± 0.104 | 0.139 ± 0.021 |
| RandomForest | 0.521 ± 0.099 | 0.224 ± 0.135 | 0.226 ± 0.103 | 0.224 ± 0.135 | 0.207 ± 0.123 | 0.211 ± 0.125 |
| XGBoost | 0.524 ± 0.104 | **0.288 ± 0.100** | 0.286 ± 0.074 | **0.288 ± 0.100** | **0.267 ± 0.100** | **0.268 ± 0.095** |
| SVM | **0.571 ± 0.068** | 0.251 ± 0.002 | **0.357 ± 0.010** | 0.251 ± 0.002 | 0.103 ± 0.028 | 0.139 ± 0.016 |

#### Cohort 199 — matched (risk + protein) — 199 subjects, 46 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | **0.679 ± 0.018** | **0.347 ± 0.079** | **0.392 ± 0.047** | **0.347 ± 0.079** | **0.407 ± 0.106** | **0.332 ± 0.095** |
| RandomForest | 0.662 ± 0.018 | 0.314 ± 0.040 | 0.387 ± 0.040 | 0.314 ± 0.040 | 0.344 ± 0.106 | 0.305 ± 0.054 |
| XGBoost | 0.596 ± 0.027 | 0.308 ± 0.091 | 0.347 ± 0.064 | 0.308 ± 0.091 | 0.296 ± 0.114 | 0.296 ± 0.099 |
| SVM | 0.582 ± 0.052 | 0.250 ± 0.000 | 0.357 ± 0.010 | 0.250 ± 0.000 | 0.090 ± 0.003 | 0.132 ± 0.003 |

#### Cohort 226 — risk only — 226 subjects, 6 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | **0.560 ± 0.038** | 0.251 ± 0.001 | 0.327 ± 0.009 | 0.251 ± 0.001 | 0.106 ± 0.050 | 0.129 ± 0.013 |
| RandomForest | 0.551 ± 0.061 | 0.300 ± 0.052 | **0.328 ± 0.051** | 0.300 ± 0.052 | 0.301 ± 0.051 | 0.297 ± 0.048 |
| XGBoost | 0.555 ± 0.072 | **0.315 ± 0.081** | 0.323 ± 0.074 | **0.315 ± 0.081** | **0.312 ± 0.092** | **0.311 ± 0.085** |
| SVM | 0.499 ± 0.037 | 0.218 ± 0.034 | 0.283 ± 0.049 | 0.218 ± 0.034 | 0.091 ± 0.013 | 0.123 ± 0.005 |

#### Cohort 226 — matched (risk + protein) — 226 subjects, 45 features

| Model | ROC-AUC (OvR) | Balanced Acc | Accuracy | Recall (macro) | Precision (macro) | F1 (macro) |
|---|---|---|---|---|---|---|
| TabPFN | **0.644 ± 0.051** | **0.318 ± 0.024** | **0.372 ± 0.042** | **0.318 ± 0.024** | **0.343 ± 0.074** | 0.303 ± 0.019 |
| RandomForest | 0.620 ± 0.040 | 0.314 ± 0.045 | 0.371 ± 0.043 | 0.314 ± 0.045 | 0.337 ± 0.114 | 0.298 ± 0.056 |
| XGBoost | 0.586 ± 0.044 | 0.318 ± 0.043 | 0.349 ± 0.020 | 0.318 ± 0.043 | 0.308 ± 0.060 | **0.307 ± 0.049** |
| SVM | 0.547 ± 0.062 | 0.227 ± 0.023 | 0.297 ± 0.034 | 0.227 ± 0.023 | 0.086 ± 0.011 | 0.123 ± 0.007 |

**Takeaways.** Adding the protein biomarkers (**matched**) consistently beats **risk-only** across both
cohorts and both targets — most strikingly in the 4-class setting, where matched ROC-AUC (OvR) jumps from
~0.48–0.56 (risk) to ~0.64–0.68. On the matched multiclass task TabPFN is the strongest model; on the
matched binary task TabPFN, RandomForest and SVM are close, with RandomForest edging ROC-AUC on cohort 226.
Risk factors alone carry little signal — the trivial "predict Not-Healthy" majority classifier (TabPFN/SVM
at 0.500 balanced accuracy) is competitive there.

---

## Dependencies

In addition to the project base dependencies (`pyproject.toml`):

- `tabpfn` — core TabPFN classifier
- `tabpfn_extensions` — AutoTabPFN (post-hoc ensembling interface)
- `xgboost`
- `openpyxl` — required to read the prospective-cohort `.xlsx` files in `Data/raw/`

---

## Notes

- AutoTabPFN is commented out, it will not be needed unless we want to benchmark many estimators. It can be removed in the future since it is also a deprecated function.
- AutoTabPFN is configured with `max_time=30` seconds; reduce this for faster runs.
- For the `protein` variable mode the feature importance plot will not highlight risk features (e.g. `enrollment_age`); set `--highlight_feature` to a protein column name (e.g. `AB73`).
- All figures are saved at 300 DPI.

## References

1. [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848)