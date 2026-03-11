"""
database.py
SQLite helper – stores every live prediction made through the dashboard.
"""

import sqlite3
import pandas as pd

DB_PATH = "fraud.db"


def create_database():
    conn = sqlite3.connect(DB_PATH)

    # Check if table exists with the correct schema; recreate if outdated
    cursor = conn.execute("PRAGMA table_info(transactions)")
    columns = {row[1] for row in cursor.fetchall()}
    required = {"fraud_prob", "risk_score", "rf_prediction", "location", "device"}

    if columns and not required.issubset(columns):
        # Old schema — drop and recreate
        conn.execute("DROP TABLE transactions")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            amount        REAL,
            location      TEXT,
            device        TEXT,
            hour          INTEGER,
            fraud_prob    REAL,
            risk_score    REAL,
            rf_prediction INTEGER,
            timestamp     DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def insert_transaction(data: dict):
    """Insert one prediction record."""
    conn = sqlite3.connect(DB_PATH)
    pd.DataFrame([data]).to_sql("transactions", conn, if_exists="append", index=False)
    conn.close()


def fetch_all_transactions() -> pd.DataFrame:
    """Return all stored prediction records."""
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql("SELECT * FROM transactions ORDER BY timestamp DESC", conn)
    except Exception:
        df = pd.DataFrame()
    conn.close()
    return df