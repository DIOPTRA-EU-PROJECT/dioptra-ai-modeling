# TabPFN Classification Pipeline

TabPFN-based classification pipeline for colorectal cancer stage prediction, comparing TabPFN and AutoTabPFN against Random Forest and XGBoost baselines across different feature sets and classification targets.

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

## Dependencies

In addition to the project base dependencies (`pyproject.toml`):

- `tabpfn` — core TabPFN classifier
- `tabpfn_extensions` — AutoTabPFN (post-hoc ensembling interface)
- `xgboost`

---

## Notes

- AutoTabPFN is commented out, it will not be needed unless we want to benchmark many estimators. It can be removed in the future since it is also a deprecated function.
- AutoTabPFN is configured with `max_time=30` seconds; reduce this for faster runs.
- For the `protein` variable mode the feature importance plot will not highlight risk features (e.g. `enrollment_age`); set `--highlight_feature` to a protein column name (e.g. `AB73`).
- All figures are saved at 300 DPI.

## References

1. [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848)