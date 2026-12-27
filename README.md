# An Intelligent System for Insider Threat Detection Using Machine Learning

A dual-layer **Insider Threat Detection System** built with Python, Streamlit, Scikit-learn, Imbalanced-learn (SMOTE), and Plotly. Combines **Rule-Based Detection (Layer 1)**, **Machine Learning Anomaly Detection (Layer 2)**, and **0–100 Intelligent Risk Scoring** in an interactive 8-tab dashboard.

## Project Structure

```text
insider-threat-detection/
├── app.py                 # Streamlit web dashboard (6 KPIs + 8 tabs)
├── ml_engine.py           # Layer 2 ML pipeline (70/30 split, SMOTE, 3-model comparison, joblib artifacts)
├── utils.py               # Preprocessing, synthetic log generator, Layer 1 rules, risk scoring, EDA helpers
├── wazuh_parser.py        # Lightweight Wazuh JSON/NDJSON parser -> 11-column schema
├── wazuh_sample.json      # Demo Wazuh JSON alert dataset (150 alerts)
├── requirements.txt       # Python dependencies (100% free & open-source)
├── artifacts/             # Saved joblib model artifacts (best_model, scaler, all_models, metadata)
├── data/
│   └── sample_logs.csv    # Bundled sample CSV logs
├── docs/
│   ├── PRD.md                    # Master Product Requirements Document (locked scope & checklist)
│   └── PHASE_1_DOCUMENTATION.md
└── khai/
    └── CLIENT_FIRST_TIME_RUN_GUIDE.md
```

## Detection Architecture

### Layer 1 — Rule-Based Detection
Flags any log entry matching one or more conditions:
- `failed_login_count >= 4`
- `data_transfer_mb >= 150`
- `file_access_count >= 60`
- `session_duration_minutes >= 300` **AND** `data_transfer_mb >= 80`

### Layer 2 — Machine Learning Anomaly Detection
- **4 Numeric Features:** `file_access_count`, `failed_login_count`, `session_duration_minutes`, `data_transfer_mb`
- **Split:** 70% Training / 30% Testing
- **Imbalance Handling:** **SMOTE** applied strictly on the training set only
- **Algorithms Compared:** `Isolation Forest`, `One-Class SVM`, `K-Means`
- **Auto-Selection:** Automatically selects the best algorithm by **F1-Score / ROC-AUC**
- **Persistence:** Saves `best_model.joblib`, `scaler.joblib`, `all_models.joblib`, and `metadata.joblib` into `artifacts/`

### Intelligent Risk Scoring (0–100)
Combines Layer 1 rule flags + Layer 2 ML anomaly score + normalized behavioral features:
- **Low:** `0 – 30`
- **Medium:** `31 – 60`
- **High:** `61 – 80`
- **Critical:** `81 – 100`

## Data Inputs
1. **Synthetic Log Generator:** Sidebar slider for `1,000 – 10,000` logs (default `5,000`) across `200` users with `~9%` injected anomalies.
2. **CSV Upload:** Supports any CSV with the 11 standard columns (`timestamp`, `user_id`, `event_type`, `login_status`, `file_access_count`, `failed_login_count`, `session_duration_minutes`, `data_transfer_mb`, `source_ip`, `destination`, `log_source`).
3. **Wazuh JSON Upload:** Parses Wazuh alert JSON/NDJSON into the 11-column schema without installing Wazuh. Includes `wazuh_sample.json` for instant demo.

## Dashboard (6 KPIs + 8 Tabs)
- **Top KPIs:** Total Users, Total Logs, Rule Flags, ML Anomalies, Critical Risk, Best Algorithm
- **Tabs:**
  1. Raw Logs
  2. User Activity Summary
  3. Rule-Based Flags
  4. ML Anomalies
  5. Charts (Risk Score Histogram + Behavioral Scatter Plot)
  6. EDA (Shape, Missing Values, Descriptive Stats, Class Balance Before/After SMOTE)
  7. Model Comparison (3-Algorithm Metrics Table + Confusion Matrix Heatmap)
  8. Intelligent Risk Ranking (Risk Distribution, Top 100 High-Risk Events, Top 10 Riskiest Users)

## How to Run (Ubuntu VM + VirtualBox Port Forwarding)

```bash
cd /home/asmarina/Documents/insider-threat-detection/insider-threat-detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Open in Windows browser via VirtualBox port forwarding (`Host 8501 -> Guest 8501`):

```text
http://localhost:8501
```
