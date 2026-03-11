"""
train_model.py
Trains Logistic Regression, Random Forest, and Linear Regression models.
Run once: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

os.makedirs("model", exist_ok=True)

df = pd.read_csv("data/transactions_large.csv")

# Encode categorical columns
le_location = LabelEncoder()
le_device   = LabelEncoder()

df["location_enc"] = le_location.fit_transform(df["location"])
df["device_enc"]   = le_device.fit_transform(df["device"])

# Save encoders for prediction use
joblib.dump(le_location, "model/le_location.pkl")
joblib.dump(le_device,   "model/le_device.pkl")

FEATURES = ["amount", "location_enc", "device_enc", "hour"]
X = df[FEATURES]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Logistic Regression ──────────────────────────────
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
joblib.dump(log_model, "model/logistic_model.pkl")

log_preds = log_model.predict(X_test)
print("=== Logistic Regression ===")
print(classification_report(y_test, log_preds))
print(f"AUC: {roc_auc_score(y_test, log_model.predict_proba(X_test)[:,1]):.4f}\n")

# ── Random Forest ────────────────────────────────────
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
joblib.dump(rf_model, "model/rf_model.pkl")

rf_preds = rf_model.predict(X_test)
print("=== Random Forest ===")
print(classification_report(y_test, rf_preds))
print(f"AUC: {roc_auc_score(y_test, rf_model.predict_proba(X_test)[:,1]):.4f}\n")

# ── Linear Regression (Risk Score) ──────────────────
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
joblib.dump(lin_model, "model/linear_model.pkl")
print("=== Linear Regression (risk score) trained ===")

print("\n✅ All models saved to model/")