# 🛡️ FraudShield – Financial Fraud Detection Dashboard

A production-ready ML-powered fraud detection system with an interactive Streamlit dashboard.

---

## 📁 Project Structure

```
fraud_detection/
├── app.py                  # ← Main Streamlit dashboard (run this)
├── train_model.py          # ← Train all ML models
├── dataset_generator.py    # ← Generate synthetic dataset
├── database.py             # ← SQLite helpers
├── requirements.txt
├── data/
│   └── transactions_large.csv   # 20,000 transaction records
├── model/
│   ├── logistic_model.pkl        # Logistic Regression
│   ├── rf_model.pkl              # Random Forest
│   ├── linear_model.pkl          # Linear Regression (risk score)
│   ├── fraud_model.pkl           # Gradient Boosting (primary)
│   └── isolation_forest.pkl      # Unsupervised anomaly detector
└── fraud.db                      # SQLite audit database
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-generate dataset
```bash
python dataset_generator.py
```

### 3. (Optional) Re-train models
```bash
python train_model.py
```

### 4. Run the dashboard
```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🤖 ML Models

| Model | Type | Purpose |
|---|---|---|
| Logistic Regression | Supervised | Fraud probability score |
| Random Forest | Supervised | Binary fraud classification |
| Gradient Boosting | Supervised | Primary fraud detection |
| Linear Regression | Supervised | Continuous risk score |
| Isolation Forest | Unsupervised | Anomaly detection |

**Features used:** `amount`, `location`, `device`, `hour`

---

## 📊 Dashboard Features

- **KPI Metrics** – Total, fraud count, legitimate count, fraud rate, avg fraud amount  
- **Live Predictor** – Enter transaction details and get instant ensemble prediction  
- **Fraud Probability Gauge** – Visual confidence meter  
- **Overview Tab** – Donut chart, amount histogram, feature importance, box plots  
- **Time Analysis** – Hourly volume + fraud overlay, fraud rate by hour, daily trend  
- **Location & Device** – City breakdown, device pie, sunburst, stacked bars  
- **Heatmaps** – City × Hour, City × Day, Amount × Hour scatter  
- **Transactions** – Highlighted live sample, DB audit log, CSV download  

---

## 🔧 Tech Stack

- **Frontend:** Streamlit + Plotly  
- **ML:** scikit-learn (Logistic Regression, Random Forest, Gradient Boosting, Isolation Forest)  
- **Database:** SQLite  
- **Data:** pandas, numpy  
