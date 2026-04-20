import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import pickle

# Load dataset
df = pd.read_excel("fraud_dataset.xlsx")

# Drop unwanted column
df = df.drop("transaction_id", axis=1)

# Features & target
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

# Categorical columns
cat_cols = ["transaction_type", "location", "device_type"]

# Preprocessing (OneHotEncoder)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ],
    remainder='passthrough'
)

# Pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier())
])

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model.fit(X_train, y_train)

# Save FULL pipeline
pickle.dump(model, open("fraud_pipeline.pkl", "wb"))

print("✅ Model + Preprocessing saved!")