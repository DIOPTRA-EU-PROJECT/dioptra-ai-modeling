# Agent Handover — dioptra-ai-modeling

## Project summary

Tabular colorectal cancer staging from protein biomarkers. 4 classes: **Healthy → NAA (non-advanced adenoma) → AA (advanced adenoma) → CRC**.

**Working directory:** `C:\Users\NefeliTzavara\VSCodeProjects\dioptra-ai-modeling`

**Python environment (use this exact executable):**
```
C:\Users\NefeliTzavara\miniconda3\envs\Yiannos_thesis\python.exe
```
Do NOT use `poetry`, `python`, or system Python — they lack the required packages.

---

## What has been done

### 1. EDA + preprocessing for new data (`1b_Create_dataset_final.py`)
Created at project root. Processes two new protein files from `Data/protein_files_final/` into the format expected by `TabPFN.py --variables protein`.

- Input: `Protein Dataset DIOPTRA - Concentrations.csv` and `Protein Dataset DIOPTRA - NetMFI.csv`
- Renames `DIOPTRA ID` → `DIOPTRAID`, `Clinical Group` → `Group`
- Z-score normalises protein columns (StandardScaler)
- Saves: `Data/processed/data_protein_concentrations.csv` and `Data/processed/data_protein_netmfi.csv`
- Generates EDA plots to `documents/images/final/` (class distribution, KDE/boxplots per protein, Pearson correlation heatmap)
- **Already run successfully.** Both CSVs exist. Plots exist.

Key stats from new data (both files are identical in structure):
- 1,656 subjects, 15 proteins (IL8, GDF15, IL1B, BAX, EPO, CYFRA21_1, CEA, FGL1, GH1, FATP4, S100A9, INSL5, RAPGEF2, MMP1, AGR2)
- Class distribution: Healthy 454 (27.4%), NAA 375 (22.6%), AA 436 (26.3%), CRC 391 (23.6%)
- Imbalance ratio: 1.21 (nearly balanced)
- High multicollinearity: FATP4–INSL5–RAPGEF2 cluster (r > 0.93); BAX–AGR2 (r = 0.85–0.88)

### 2. Bug fix in `TabPFN.py`
Two fixes were applied:

**Fix 1 (~line 326):** `--variables protein` branch previously hardcoded the data path.
```python
# Before:
df = pd.read_csv("Data/processed/data_protein.csv", index_col=0)
# After:
df = pd.read_csv(DATA_PATH, index_col=0)
```

**Fix 2 (~line 17):** Added non-interactive matplotlib backend before pyplot import:
```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```
Without this fix the script hangs indefinitely when `--save_fig` is used in a background/headless process.

### 3. Comparison script (`TabPFN/compare_results.py`)
Created. Reads all `results.txt` files and outputs a markdown comparison table to `TabPFN/comparison_tables.md`.

---

## What still needs to be done

### Run the 4 benchmark experiments

All 4 were attempted but stopped due to the matplotlib hang (now fixed). **Run these in order** from the project root:

```powershell
$py = "C:\Users\NefeliTzavara\miniconda3\envs\Yiannos_thesis\python.exe"

# 1. Concentrations — 4-class
& $py TabPFN.py --variables protein --data_path Data/processed/data_protein_concentrations.csv --classes 4 --save_fig --output_path TabPFN/final_concentrations

# 2. Concentrations — binary (Healthy vs Not Healthy)
& $py TabPFN.py --variables protein --data_path Data/processed/data_protein_concentrations.csv --classes 2 --save_fig --output_path TabPFN/final_concentrations

# 3. NetMFI — 4-class
& $py TabPFN.py --variables protein --data_path Data/processed/data_protein_netmfi.csv --classes 4 --save_fig --output_path TabPFN/final_netmfi

# 4. NetMFI — binary
& $py TabPFN.py --variables protein --data_path Data/processed/data_protein_netmfi.csv --classes 2 --save_fig --output_path TabPFN/final_netmfi
```

Each run takes ~3–10 minutes. Results land in:
```
TabPFN/final_concentrations/binary/protein/results.txt
TabPFN/final_concentrations/multiclass/protein/results.txt
TabPFN/final_netmfi/binary/protein/results.txt
TabPFN/final_netmfi/multiclass/protein/results.txt
```

### Generate comparison table

After all 4 runs finish:
```powershell
& $py TabPFN/compare_results.py
```
Outputs `TabPFN/comparison_tables.md` — a markdown table comparing original 39-protein (n=314) vs Concentrations 15-protein (n=1656) vs NetMFI 15-protein (n=1656), for both binary and multiclass, across all 4 models (TabPFN, RandomForest, XGBoost, SVM).

---

## Key files

| File | Purpose |
|------|---------|
| `TabPFN.py` | Main benchmark script (fixed) |
| `1b_Create_dataset_final.py` | EDA + preprocessing for new protein files (done) |
| `TabPFN/compare_results.py` | Cross-dataset comparison table generator |
| `Data/processed/data_protein_concentrations.csv` | Processed, normalised concentrations data |
| `Data/processed/data_protein_netmfi.csv` | Processed, normalised NetMFI data |
| `TabPFN/{binary,multiclass}/protein/results.txt` | Existing results (original 39-protein data) |
| `documents/images/final/` | EDA plots for new data |

## TabPFN.py flags reference

| Flag | Description |
|------|-------------|
| `--variables` | `protein` / `risk` / `all` |
| `--data_path` | Path to processed CSV (overrides default) |
| `--classes` | `4` (Healthy/NAA/AA/CRC) or `2` (Healthy vs rest) |
| `--save_fig` | Save plots to output_path |
| `--output_path` | Output directory (default: `TabPFN/`) |

## Existing results (original dataset, for comparison)

**Binary (Healthy vs Not Healthy), protein-only, n=314, 39 proteins:**
| Model | ROC-AUC | Balanced Acc | Recall |
|-------|---------|-------------|--------|
| TabPFN | 0.680 ± 0.155 | 0.537 ± 0.047 | 0.901 |
| RandomForest | 0.642 ± 0.138 | 0.579 ± 0.065 | 0.573 |
| XGBoost | 0.608 ± 0.141 | 0.531 ± 0.064 | 0.620 |
| SVM | 0.527 ± 0.030 | 0.500 ± 0.000 | 1.000 (degenerate) |

**Multiclass (4-class), protein-only, n=314, 39 proteins:**
| Model | ROC-AUC (OvR) | Balanced Acc |
|-------|--------------|-------------|
| TabPFN | 0.620 ± 0.108 | 0.419 ± 0.064 |
| RandomForest | 0.635 ± 0.095 | 0.430 ± 0.059 |
| XGBoost | 0.591 ± 0.088 | 0.371 ± 0.059 |
| SVM | 0.500 ± 0.000 | 0.250 ± 0.000 (degenerate) |

---

## Research questions to answer

1. **Does NetMFI outperform Concentrations?** Same 15 proteins, same subjects — only the measurement scale differs. If NetMFI is better, it's purely a signal-encoding effect.
2. **Do 15 named proteins outperform 39 coded proteins?** The new cohort is 5× larger (1,656 vs 314) and better balanced. Both sample size and feature count change together.
3. **Does more data (1,656 vs 314) help despite fewer features?** The original cohort had severe class imbalance (ratio 4.77); the new one is nearly balanced (ratio 1.21) — this alone may explain any improvement.
