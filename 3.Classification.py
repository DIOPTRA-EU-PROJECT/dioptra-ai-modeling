"""
Random Forest Classification with Class Imbalance Handling
==========================================================
This script demonstrates binary classification using Random Forest with two approaches:
1. Class weighting to handle imbalanced data
2. SMOTE oversampling for synthetic minority class generation

Author: Ioannis
Date: January 2026
"""

# %% [markdown]
# # Binary Classification with Random Forest

# %%
# =============================================================================
# Import Required Libraries
# =============================================================================
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from utils.evaluator import model_evaluation
from imblearn.over_sampling import SMOTE

# %% [markdown]
# ## Data Loading and Preprocessing

# %%
# =============================================================================
# Load and Prepare Data
# =============================================================================

# Load dataset and remove missing values
df = pd.read_csv("Data/processed/data.csv").dropna()

# Remove unnecessary identifier column
df.drop(["DIOPTRAID"], axis=1, inplace=True)
df['class'] = df['class'].apply(lambda x: 'Healthy' if x == 'Healthy' else 'Not Healthy')

# Split data into training (80%) and test (20%) sets
# Stratification ensures class distribution is preserved in both sets
df_train, df_test = train_test_split(
    df, 
    test_size=0.2, 
    stratify=df['class'], 
    random_state=42
)

# Separate features (X) and target variable (y)
X_train = df_train.iloc[:, :-1].values
y_train = df_train.iloc[:, -1].values
X_test = df_test.iloc[:, :-1].values
y_test = df_test.iloc[:, -1].values

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Class distribution in training set:\n{pd.Series(y_train).value_counts()}\n")

# %% [markdown]
# ## Approach 1: Random Forest with Class Weighting

# %%
# =============================================================================
# Model Training with Class Weighting
# =============================================================================

# Initialize Random Forest classifier with balanced class weights
# This approach assigns higher weights to minority class samples
model_weighted = RandomForestClassifier(
    n_estimators=25,
    max_depth=2,
    class_weight='balanced',  # Automatically adjust weights inversely proportional to class frequencies
    n_jobs=-1,
    random_state=42
)

# Train the model
model_weighted.fit(X_train, y_train)

# Evaluate on training set
train_pred_weighted = model_weighted.predict(X_train)

print("=" * 60)
print("Approach 1: Class Weighting")
# Evaluate model
model_evaluation(model_weighted, X_train, y_train, dataset_name="Training")
model_evaluation(model_weighted, X_test, y_test, dataset_name="Test")


# %% [markdown]
# ## Approach 2: Random Forest with SMOTE Oversampling

# %%
# =============================================================================
# Data Resampling with SMOTE
# =============================================================================

# Apply SMOTE to generate synthetic samples for the minority class
# k_neighbors=2 is used to handle small minority class sizes
smote = SMOTE(random_state=42, k_neighbors=2)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Original training set size: {len(X_train)}")
print(f"Resampled training set size: {len(X_train_resampled)}")
print(f"Class distribution after SMOTE:\n{pd.Series(y_train_resampled).value_counts()}\n")

# =============================================================================
# Model Training with SMOTE-Resampled Data
# =============================================================================

# Initialize Random Forest without class weighting
# SMOTE has already balanced the classes through synthetic oversampling
model_smote = RandomForestClassifier(
    n_estimators=50,
    max_depth=4,
    n_jobs=-1,
    random_state=42
)

# Train the model on resampled data
model_smote.fit(X_train_resampled, y_train_resampled)

# Evaluate on original (non-resampled) training set
# Important: We evaluate on the original data to get realistic performance metrics
train_pred_smote = model_smote.predict(X_train)

print("=" * 60)
print("Approach 2: SMOTE Oversampling")
# Evaluate model
model_evaluation(model_smote, X_train, y_train, dataset_name="Training")
model_evaluation(model_smote, X_test, y_test, dataset_name="Test")