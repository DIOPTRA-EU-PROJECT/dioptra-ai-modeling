# Protein Biomarker Classification for Colorectal Cancer Detection

Machine learning pipeline for multi-class classification of colorectal cancer progression stages using protein biomarkers and patient demographics.

---

## Project Overview

Classification of patients into four disease stages based on 45 protein biomarkers and patient demographic data:

- **Class 0**: Healthy
- **Class 1**: Adenoma
- **Class 2**: Advanced Adenoma
- **Class 3**: CRC (Colorectal Cancer)

---

## Dataset

### Raw Data
- `Protein dataset 1.csv`: 314 records, 45 protein biomarkers
- `dioptra_data.json`: Patient metadata (age, sex, smoking, diagnosis)

### Processed Dataset
- **Records**: 141 (after removing missing values)
- **Features**: 48 total
  - 45 protein biomarkers
  - 3 patient features (enrollment_age, sex, smoking_years)
- **Target**: class (4 categories)

### Class Distribution
| Class | Count | Percentage |
|-------|-------|------------|
| Healthy | 62 | 43.97% |
| Adenoma | 36 | 25.53% |
| Advanced Adenoma | 30 | 21.28% |
| CRC | 13 | 9.22% |

---

## Project Structure
```
dioptra-ml/
├── Data/
│   ├── raw/
│   │   ├── Protein dataset 1.csv
│   │   └── dioptra_data.json
│   └── processed/
│       └── data.csv
├── documents/
│   └── images/
├── utils/
│   ├── evaluator.py
│   └── explanator.py
├── 1_Create_dataset.py
├── 2_EDA.py
├── 3_Classification.py
├── 4_Explanator.py
├── pyproject.toml
└── README.md
```

---

## Installation

This project uses **Poetry** for dependency management.

### Prerequisites
- Python >= 3.11, < 4.0 (excluding 3.14.1)
- Poetry

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd dioptra-ml

# Install dependencies with Poetry
poetry install

# Activate the virtual environment
poetry shell
```

### Dependencies

The project uses the following main dependencies (managed in `pyproject.toml`):

- **Data Processing**: pandas, numpy (>=2.4.1)
- **Visualization**: matplotlib (>=3.10.8), seaborn (>=0.13.2)
- **Machine Learning**: scikit-learn (>=1.8.0), imblearn (>=0.0)
- **Explainability**: lime
- **Statistical Analysis**: scipy (>=1.17.0), phik (>=0.12.5), ennemi (>=1.5.0)

---

## Pipeline

### 1. Data Preprocessing (1_Create_dataset.py)

Merges protein biomarker data with patient metadata.

**Steps**:
1. Load protein CSV and metadata JSON
2. Map demographic features by DIOPTRA ID
3. Convert numeric classes to categorical labels
4. Save processed dataset

**Run**:
```bash
poetry run python 1_Create_dataset.py
```

**Output**: `Data/processed/data.csv`

---

### 2. Exploratory Data Analysis (2_EDA.py)

Comprehensive analysis using `ProteinEDA` class.

**Features**:
- Data summary and descriptive statistics
- Class distribution visualization
- Feature distributions (KDE + boxplots for 48 features)
- Correlation analysis:
  - Pearson correlation (107 pairs with |r| > 0.7)
  - VIF analysis (11 features with VIF > 10)
  - Phi-K correlation (top: YJ65, KV74, AB73)
  - Mutual Information (top: XI13, YJ65, OI35)

**Run**:
```bash
poetry run python 2_EDA.py
```

**Usage in code**:
```python
from EDA import ProteinEDA

# Initialize
eda = ProteinEDA(df, target_col='class', image_dir='documents/images')

# Run full analysis
results = eda.run_full_analysis()
```

**Output**: High-resolution figures (300 DPI) in `documents/images/`

---

### 3. Baseline Classification (3_Classification.py)

Random Forest classifier with two class imbalance handling approaches.

**Configuration**:
- Model: Random Forest (n_estimators=50, max_depth=4)
- Split: 80% train (112 samples), 20% test (29 samples)
- Stratified split

**Run**:
```bash
poetry run python 3_Classification.py
```

#### Approach 1: Class Weighting

Balanced class weights inversely proportional to frequencies.

**Results**:
- Training Accuracy: 98.21%
- Test Accuracy: 51.72%
- Test Macro F1: 0.43

#### Approach 2: SMOTE Oversampling

Synthetic minority oversampling (k_neighbors=2).

**Results**:
- Training Accuracy: 95.54%
- Test Accuracy: 44.83%
- Test Macro F1: 0.43
- Resampled training: 196 samples (49 per class)

---

### 4. Model Explainability (4_Explanator.py)

LIME (Local Interpretable Model-agnostic Explanations) for model interpretability.

**Configuration**:
- Simplified binary classification: Healthy vs. Not Healthy
- Model: Random Forest (n_estimators=25, max_depth=2)
- Explainer: LIME Tabular with categorical feature support

**Run**:
```bash
poetry run python 4_Explanator.py
```

**Features**:
- Binary classification simplification for clearer interpretability
- LIME explanations showing top contributing biomarkers
- Human-readable feature names (e.g., "Biomarker GT05")
- Categorical feature handling (sex)
- Instance-level prediction explanations with probability scores

**Example Output**:
```
The model predicts that the patient has a 69% probability of 'Healthy', based on the following factors:
- Biomarker GT05 <= -2.04
- Biomarker ST45 <= -0.46
- Biomarker XG03 <= -1.25
- Biomarker XU36 <= -1.47
- Biomarker VP89 <= -0.44
```

**Usage in code**:
```python
from utils.explanator import generate_explanation

# Generate explanation for a specific instance
explanation = generate_explanation(
    model=model, 
    explainer=explainer, 
    instance=X_train[idx]
)
```

---

## Quick Start
```bash
# Install dependencies
poetry install

# Activate environment
poetry shell

# Run complete pipeline
python 1_Create_dataset.py
python 2_EDA.py
python 3_Classification.py
python 4_Explanator.py
```

---

## Key Findings

### Challenges Identified
1. **Severe Overfitting**: 46-51% gap between train and test accuracy
2. **Small Test Set**: Only 29 samples (3 CRC, 6 Advanced Adenoma)
3. **Class Imbalance**: CRC class only 9.22% of data
4. **Multicollinearity**: 11 features with VIF > 10
5. **Poor Disease Detection**: Advanced Adenoma recall only 17%

### Recommendations
1. Implement cross-validation for robust evaluation
2. Reduce model complexity (max_depth=2-3)
3. Feature selection to remove multicollinear features
4. Collect more data, especially for CRC class
5. Focus on recall for disease classes
6. Try alternative models (XGBoost, Logistic Regression with regularization)
7. Leverage model explainability (LIME) to identify key biomarkers and validate clinical relevance

---

## Project Metadata

- **Project Name**: dioptra-ml
- **Version**: 0.1.0
- **Author**: ilivieris (livieris@novelcore.eu)
- **Python Version**: >=3.11, <4.0 (excluding 3.14.1)
- **Dependency Management**: Poetry
- **Package Mode**: False (application/script project)

---

## Development

### Adding Dependencies
```bash
# Add a new dependency
poetry add dioptra_ml

# Add a development dependency
poetry add --group dev dioptra_ml
```

### Updating Dependencies
```bash
# Update all dependencies
poetry update

# Update specific package
poetry update dioptra_ml
```

---

## Contact

For questions or collaboration:
- **Author**: Ioannis Livieris
- **Email**: livieris@novelcore.eu
- **Date**: January 2026