"""
Training script for the phishing detection ML model.

Usage:
    python train.py

Reads Dataset.csv, drops non-numeric columns, trains a RandomForest
classifier, reports accuracy, and saves the model + feature names.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Force UTF-8 encoding on standard output to prevent errors on Windows console
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


# ─── Configuration ────────────────────────────────────────────────────
DATASET_PATH = "Dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "phishing_model.joblib")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.json")

N_ESTIMATORS = 100
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ─── Load Dataset ─────────────────────────────────────────────────────
print("📂 Loading dataset...")
data = pd.read_csv(DATASET_PATH, on_bad_lines="skip", low_memory=False)
print(f"   Loaded {len(data)} rows × {len(data.columns)} columns")

# ─── Drop Text / Non-Numeric Columns ─────────────────────────────────
# Identify and drop object (text) columns — Domain, TLD, Title, etc.
text_cols = data.select_dtypes(include=["object"]).columns.tolist()
if text_cols:
    print(f"🗑️  Dropping text columns: {text_cols}")
    data = data.drop(columns=text_cols)

# Convert all remaining columns to numeric (coerce errors to NaN)
data = data.apply(pd.to_numeric, errors="coerce")

# Drop columns that are entirely NaN after conversion
nan_cols = data.columns[data.isna().all()].tolist()
if nan_cols:
    print(f"🗑️  Dropping NaN columns: {nan_cols}")
    data = data.drop(columns=nan_cols)

# Fill remaining NaN values with 0
data = data.fillna(0)

# ─── Split Features & Label ───────────────────────────────────────────
# Last column is the label
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

feature_names = X.columns.tolist()
print(f"✅ Using {len(feature_names)} features")
print(f"   Label distribution: {dict(y.value_counts())}")

# ─── Train / Test Split ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")

# ─── Train Model ─────────────────────────────────────────────────────
print("🚀 Training RandomForest classifier...")
model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    max_depth=20,
    min_samples_split=5,
)
model.fit(X_train, y_train)

# ─── Evaluate ─────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*50}")
print(f"✅ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*50}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"]))

# ─── Save Model & Feature Names ──────────────────────────────────────
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, MODEL_PATH)
print(f"💾 Model saved → {MODEL_PATH}")

with open(FEATURES_PATH, "w") as f:
    json.dump(feature_names, f, indent=2)
print(f"💾 Feature names saved → {FEATURES_PATH}")

# ─── Top Features ─────────────────────────────────────────────────────
importances = model.feature_importances_
top_indices = np.argsort(importances)[::-1][:10]
print("\n🏆 Top 10 Most Important Features:")
for i, idx in enumerate(top_indices, 1):
    print(f"   {i}. {feature_names[idx]}: {importances[idx]:.4f}")

print("\n✅ Training complete!")