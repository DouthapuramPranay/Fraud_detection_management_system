"""
dataset_generator.py
Generates synthetic financial transaction data for fraud detection.
Run once: python dataset_generator.py
"""

import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

np.random.seed(42)
n = 20000

LOCATIONS = ["LA", "New York", "Phoenix", "Chicago", "Houston"]
DEVICES   = ["Desktop", "Mobile"]

data = {
    "transaction_id": range(1, n + 1),
    "amount":   np.random.randint(10, 10000, n).astype(float),
    "location": np.random.choice(LOCATIONS, n),
    "device":   np.random.choice(DEVICES, n),
    "hour":     np.random.randint(0, 24, n),
    "day":      np.random.randint(1, 31, n),
}

df = pd.DataFrame(data)

# Fraud rule: high amount + late night + mobile
df["is_fraud"] = (
    (df["amount"] > 7000) &
    (df["hour"] < 6) &
    (df["device"] == "Mobile")
).astype(int)

df.to_csv("data/transactions_large.csv", index=False)
print(f"✅ Dataset created: {len(df):,} rows  |  Fraud: {df.is_fraud.sum():,}")