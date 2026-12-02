import sqlite3
from pathlib import Path
import pandas as pd
DB = Path(__file__).resolve().parents[1] / "database" / "tracker.db"

def init_db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT, records INTEGER, suspicious INTEGER,
            anomalies INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )""")

def save_analysis(source, count, results):
    suspicious = int((results["Prediction"] != "BENIGN").sum())
    anomalies = int((results["Anomaly"] == "Unusual").sum())
    with sqlite3.connect(DB) as con:
        con.execute("INSERT INTO analyses(source,records,suspicious,anomalies) VALUES(?,?,?,?)",
                    (str(source), int(count), suspicious, anomalies))

def load_history():
    init_db()
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query("SELECT * FROM analyses ORDER BY id DESC LIMIT 100", con)
