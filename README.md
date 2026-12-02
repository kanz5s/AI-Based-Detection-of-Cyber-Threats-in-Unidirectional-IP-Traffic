# TRACKER — AI-Based Detection of Cyber Threats in Unidirectional IP Traffic

An educational Python application for analyzing authorized network-flow CSV datasets, training ML classifiers, screening unusual patterns, explaining results, and exporting reports.

## Important scope and honesty notes
- The built-in demo data is **synthetic** and is included only to demonstrate that the application runs end-to-end. It is not real network traffic and must not be used to claim real-world model performance.
- For supervised training, upload a labeled CSV with at least two classes. The app recognizes common CICIDS-style columns and retains other numeric columns as additional features.
- CICIDS2017-style flow exports may contain bidirectional aggregate statistics. Source/destination columns being present does not prove that all features are strictly unidirectional. Verify the dataset's feature semantics and document any transformation.
- Predictions and anomaly flags are screening signals, not proof of malicious activity.
- Use only datasets and network data you are authorized to analyze. Live packet capture and active network actions are intentionally not enabled.

## Features
- CSV upload, preview and validation
- Cleaning of missing, nonnumeric, infinite and extreme numeric values
- Direction-aware source/destination fields where available
- Derived packet-rate and byte-rate features
- Random Forest classifier and Decision Tree baseline
- Isolation Forest anomaly screening
- Accuracy, precision, recall, F1, classification report and confusion matrix
- Evidence summary for each flow
- Streamlit dashboard, flow explorer and charts
- SQLite analysis history
- CSV predictions and JSON summary export
- Bash scripts for setup, execution, dataset inspection and backups

## Requirements
- Python 3.10–3.12 recommended
- Linux, macOS or Windows
- Internet connection for first-time dependency installation

## Run on Windows (PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Run on Linux / macOS
```bash
chmod +x scripts/*.sh
./scripts/setup.sh
./scripts/run_tracker.sh
```

Or manually:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## First demonstration
1. Open **Upload & Analyze**.
2. Click **Load built-in demo dataset**.
3. Click **Validate, train and analyze**.
4. Explore Overview, Threat Detection and Model Performance.
5. Export CSV predictions and the JSON report.

## CSV input
The app can recognize common aliases for:
- Source IP / Src IP
- Destination IP / Dst IP
- Source Port / Src Port
- Destination Port / Dst Port
- Protocol / Proto
- Flow Duration / Duration
- Total Fwd Packets / Total Packets
- Total Length of Fwd Packets / Total Bytes
- Label / Class / Target / Attack

Other numeric columns with sufficient numeric values are included as additional features. Select the target/label column in the upload page if auto-detection does not find it. The supervised pipeline requires at least two target classes. If no label exists, Isolation Forest still provides unsupervised screening.

## Linux & Shell Programming component
- `scripts/setup.sh`: virtual environment and dependency setup
- `scripts/run_tracker.sh`: launch app and save execution log
- `scripts/analyze_dataset.sh`: safe read-only CSV inspection
- `scripts/backup_results.sh`: timestamped backup of results/database

## Testing
```bash
python -m unittest discover -s tests -v
```

## Suggested report screenshots
1. Dashboard overview
2. CSV upload and preview
3. Preprocessing notes
4. Prediction table
5. Selected-flow evidence summary
6. Confusion matrix and metrics
7. Feature importance
8. Flow Explorer
9. Exported report
10. Bash scripts executing in terminal

## Project structure
```text
Tracker/
├── app.py
├── requirements.txt
├── README.md
├── src/
├── scripts/
├── tests/
├── data/
├── models/
├── database/
└── results/
```

## Academic reporting
Report actual test metrics from the dataset you used. State the train/test split, dataset name/version, selected label column, preprocessing decisions, and limitations. Do not copy demo metrics as research results. Cite the dataset and software documentation used.
