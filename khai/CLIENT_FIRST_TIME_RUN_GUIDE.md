# Run Guide — An Intelligent System for Insider Threat Detection Using Machine Learning

**Client:** Khai  
**Project:** An Intelligent System for Insider Threat Detection Using Machine Learning  
**Environment:** Ubuntu VM (VirtualBox Port Forwarding: Host `8501` → Guest `8501`)

---

## 1. First-Time Setup (Ubuntu VM)

Open Terminal in Ubuntu VM and navigate into the project folder:

```bash
cd /home/asmarina/Documents/insider-threat-detection/insider-threat-detection
```

Create virtual environment (only needed once if `venv` does not exist yet):

```bash
python3 -m venv venv
```

Activate virtual environment and install dependencies:

```bash
source venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Start the Application

```bash
cd /home/asmarina/Documents/insider-threat-detection/insider-threat-detection
source venv/bin/activate
python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

---

## 3. Open from Windows Browser

With VirtualBox Port Forwarding (`Host 8501 → Guest 8501`), open:

```text
http://localhost:8501
```

---

## 4. Quick Demo Walkthrough

1. **Default Launch:** Automatically generates **5,000 synthetic logs** across **200 users** (~9% injected anomalies), runs Layer 1 rules + Layer 2 ML (SMOTE + 3 algorithms), saves artifacts to `artifacts/`, and displays all 6 KPIs and 8 tabs.
2. **Adjust Synthetic Dataset:** Use the sidebar slider (`1,000–10,000` logs) and click **Generate & Run Analysis**.
3. **CSV Upload:** Switch sidebar Data Source to **Upload CSV** (must contain the 11 required columns) or click **Load Bundled Sample CSV**.
4. **Wazuh JSON Demo (No Full Wazuh Needed):** Switch sidebar Data Source to **Upload Wazuh JSON** and upload a Wazuh JSON alert file or click **Load Sample Wazuh JSON** (`wazuh_sample.json`).

---

## 5. 8 Dashboard Tabs

| Tab | Contents |
|---|---|
| 1. Raw Logs | Filterable 11-column log table + CSV export |
| 2. User Activity Summary | Per-user behavioral totals, flags, and risk scores |
| 3. Rule-Based Flags | Layer 1 rule thresholds, breakdown chart, flagged events |
| 4. ML Anomalies | Layer 2 best model results, Rule vs ML overlap, anomaly table |
| 5. Charts | Risk Score Histogram (0–100) + Interactive Behavioral Scatter Plot |
| 6. EDA | Dataset shape, missing values, stats, class balance (Before/After SMOTE) |
| 7. Model Comparison | Isolation Forest vs One-Class SVM vs K-Means table + Confusion Matrix |
| 8. Intelligent Risk Ranking | Risk distribution, Top 100 High-Risk Events, Top 10 Riskiest Users |

---

## 6. Stop the App

Press `Ctrl + C` in the Ubuntu VM terminal.
