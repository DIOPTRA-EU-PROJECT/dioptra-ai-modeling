import os
import json
import pandas as pd

# -----------------------------
# Load the main protein dataset
# -----------------------------
# Read CSV file; first column is used as the index
#df = pd.read_csv("Data/raw/Protein dataset 1.csv", index_col=0)
df = pd.read_csv("Data/protein_files_new/Protein_data_260612.csv")


# Preview the first few rows (useful for sanity checks in notebooks)
df.head()

# ------------------------------------
# Load metadata from the JSON file
# ------------------------------------
with open("Data/raw/dioptra_data.json", "r") as f:
    data = json.load(f)

# -------------------------------------------------------
# Add enrollment age based on DIOPTRA ID
# -------------------------------------------------------
# Create a lookup dictionary: dioptra_id -> enrollment_age
d = {item['dioptra_id']: item['enrollment_age'] for item in data['results']}
# Map enrollment age to the dataframe; use None if ID is missing
df['enrollment_age'] = df['DIOPTRAID'].apply(lambda x: d[x] if x in d else None)

# -------------------------------------------------------
# Add sex information
# -------------------------------------------------------
# Create a lookup dictionary: dioptra_id -> sex
d = {item['dioptra_id']: item['sex'] for item in data['results']}
# Map sex to the dataframe
df['sex'] = df['DIOPTRAID'].apply(lambda x: d[x] if x in d else None)

# -------------------------------------------------------
# Add smoking years information
# -------------------------------------------------------
# Create a lookup dictionary: dioptra_id -> smoking_years
d = {item['dioptra_id']: item['smoking_years'] for item in data['results']}
# Map smoking years to the dataframe
df['smoking_years'] = df['DIOPTRAID'].apply(lambda x: d[x] if x in d else None)

# -------------------------------------------------------
# Add diagnostic class information
# -------------------------------------------------------
# Create a lookup dictionary: dioptra_id -> diagnosis class
d = {item['dioptra_id']: item['dioptra_group_diagnosis'] for item in data['results']}
# Map diagnosis class to the dataframe
df['class'] = df['DIOPTRAID'].apply(lambda x: d[x] if x in d else None)

# -------------------------------------------------------
# Normalize class labels
# -------------------------------------------------------
# Convert classes from 1-based indexing to 0-based indexing
df['class'] = (df['class'] - 1).astype('Int64')

# Create mapping from numeric class to human-readable labels
class_mapping = {
    0: 'Healthy',
    1: 'Adenoma',
    2: 'Advanced Adenoma',
    3: 'CRC'
}

# Apply mapping to replace numeric class with categorical labels
df['class'] = df['class'].map(class_mapping)

# ------------------------------------
# Save the processed dataset
# ------------------------------------
# Ensure output directory exists
os.makedirs("Data/processed", exist_ok=True)

# Save final dataframe to CSV
df.to_csv("Data/processed/data.csv", index=False)
