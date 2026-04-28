# %%
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from utils.evaluator import model_evaluation
from utils.explanator import generate_explanation

# %%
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
X_train, y_train = df_train.iloc[:, :-1].values, df_train.iloc[:, -1].values
X_test, y_test = df_test.iloc[:, :-1].values, df_test.iloc[:, -1].values

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"Class distribution in training set:\n{pd.Series(y_train).value_counts()}\n")

# %%
# Initialize Random Forest classifier with balanced class weights
# This approach assigns higher weights to minority class samples
model = RandomForestClassifier(
    n_estimators=25,
    max_depth=2,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)

# Evaluate model
model_evaluation(model, X_train, y_train, dataset_name="Training")
model_evaluation(model, X_test, y_test, dataset_name="Test")

# %%
from lime import lime_tabular

features = list(df.columns[:-1])
features = [f"Biomarker {x}" if i <= 44 else x for i, x in enumerate(features)]    

# Identify categorical features by name
categorical_feature_names = ['sex']  # Add other categorical features if needed
categorical_features = [i for i, name in enumerate(features) if name in categorical_feature_names]

# Create categorical names mapping
categorical_names = {}
if 'sex' in features:
    sex_idx = features.index('sex')
    categorical_names[sex_idx] = ['male', 'female']

explainer = lime_tabular.LimeTabularExplainer(
    training_data=X_train,
    feature_names=features,
    categorical_features=categorical_features,
    categorical_names=categorical_names,
    class_names=list(df['class'].unique()),
    mode="classification",
)

idx = 17
new_instance = X_train[idx]
prediction = model.predict(new_instance.reshape(1, -1))[0]
probability = np.max(model.predict_proba(new_instance.reshape(1, -1))) * 100


# Generate explanation
explanation = generate_explanation(model=model, explainer=explainer, instance=X_train[idx])

print("\n" + 100*"-" + "\n")
print("Explanation on a random instance: ", explanation)