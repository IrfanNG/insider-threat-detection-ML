# Product Requirements Document (PRD)

**Project Title:** An Intelligent System for Insider Threat Detection Using Machine Learning  
**Client:** Khai  
**Repository:** `IrfanNG/insider-threat-detection-ML`  
**Status:** Baseline Locked (v2.0)  
**Last Updated:** 2026-12-27  

> **Purpose:** This PRD is the single source of truth for scope, technical contracts, ML specifications, UI requirements, and out-of-scope guardrails. Every future change or enhancement MUST pass the **Change Control Checklist** at the bottom of this document so the project never drifts from client requirements.

---

## 1. Product Overview & Objectives

Build a **100% free, open-source Python + Streamlit web application** that detects insider threats using a **dual-layer detection architecture** (Layer 1 Rule-Based + Layer 2 Machine Learning with SMOTE) combined into an **Intelligent Risk Scoring engine (0–100)**.

The application must run reliably inside the client's **Ubuntu VirtualBox VM** and be accessible from the Windows host browser via VirtualBox port forwarding at `http://localhost:8501`.

---

## 2. Locked Project Folder Structure

The root directory MUST preserve the following files and folders:

```text
insider-threat-detection/
├── app.py                  # Streamlit web console (6 KPIs, 8 views, sidebar icon-rail, pagination)
├── ml_engine.py            # Layer 2 ML pipeline (70/30 split, SMOTE, 3 models, joblib artifacts)
├── utils.py                # Cleaning, synthetic log generator, Layer 1 rules, risk scoring, EDA
├── wazuh_parser.py         # Lightweight Wazuh JSON/NDJSON parser -> 11-column schema
├── wazuh_sample.json       # Demo Wazuh JSON alert dataset
├── requirements.txt        # Free/open-source Python dependencies
└── artifacts/              # Saved joblib artifacts (best_model, scaler, all_models, metadata)
```

Supporting files permitted without breaking the contract: `.streamlit/config.toml`, `data/sample_logs.csv`, `docs/PRD.md`, `docs/PHASE_1_DOCUMENTATION.md`, `khai/CLIENT_FIRST_TIME_RUN_GUIDE.md`, `README.md`.

---

## 3. Data Schema & Input Contracts (Non-Negotiable)

### 3.1 Canonical 11-Column Log Schema
All data sources (Synthetic, CSV upload, Wazuh JSON parser) MUST produce a cleaned DataFrame with these exact 11 columns:

1. `timestamp`
2. `user_id`
3. `event_type`
4. `login_status`
5. `file_access_count`
6. `failed_login_count`
7. `session_duration_minutes`
8. `data_transfer_mb`
9. `source_ip`
10. `destination`
11. `log_source`

### 3.2 Required Data Inputs (Sidebar)
1. **Synthetic Log Generator:**
   - Slider range: `1,000` to `10,000` logs (default: `5,000`)
   - User cohort: `200` users
   - Anomaly injection rate: `~9%` realistic insider-threat anomalies
2. **CSV Upload:**
   - Accepts any `.csv` file and validates all 11 required columns with clear error messages if missing.
   - Bundled `data/sample_logs.csv` available for quick testing.
3. **Wazuh JSON Upload (Lightweight Parser — No Full Wazuh Install):**
   - Parses Wazuh alert JSON (JSON array, NDJSON `alerts.json`, or Elasticsearch `hits.hits`) into the exact 11-column schema via `wazuh_parser.py`.
   - Must include bundled `wazuh_sample.json` for one-click demo.

---

## 4. Functional Requirements

### FR-1 — Layer 1: Rule-Based Detection (`utils.py`)
A log entry MUST be flagged (`rule_flag = 1`) if **any** of the following conditions are true:

| Rule ID | Condition |
|---|---|
| `R1` | `failed_login_count >= 4` |
| `R2` | `data_transfer_mb >= 150` |
| `R3` | `file_access_count >= 60` |
| `R4` | `session_duration_minutes >= 300` **AND** `data_transfer_mb >= 80` |

Each flagged log must store human-readable `rule_reasons`.

### FR-2 — Layer 2: Machine Learning Pipeline (`ml_engine.py`)
- **Features (exact 4 numeric columns):**
  - `file_access_count`
  - `failed_login_count`
  - `session_duration_minutes`
  - `data_transfer_mb`
- **Train/Test Split:** `70%` training / `30%` testing (stratified when both classes have ≥ 2 samples).
- **Scaling:** `StandardScaler` fit strictly on training set only (zero test leakage).
- **Imbalance Handling:** **SMOTE** (`imbalanced-learn`) applied **strictly on the training set only**; test set must remain untouched.
- **Algorithms Compared (all 3 required):**
  1. `Isolation Forest`
  2. `One-Class SVM`
  3. `K-Means`
- **Automatic Selection:** Evaluate all 3 models on the 30% test set and automatically select the best model by **F1-Score / ROC-AUC**.
- **Model Persistence:** Save artifacts into `artifacts/` using `joblib` (`best_model.joblib`, `scaler.joblib`, `all_models.joblib`, `metadata.joblib`).
- **Label Handling Fallback:** Use injected `is_anomaly` ground truth for synthetic data; when external CSV/Wazuh JSON lacks a ground-truth label column, use Layer 1 `rule_flag` as proxy labels without crashing.

### FR-3 — Intelligent Risk Scoring (`utils.py`)
Combine **Layer 1 rule flag** + **Layer 2 ML anomaly** + **normalized numeric feature values** into a single **0–100 risk score** per log entry.

Exact categorical thresholds:

| Risk Level | Score Range |
|---|---|
| **Low** | `0 – 30` (`<= 30`) |
| **Medium** | `31 – 60` |
| **High** | `61 – 80` |
| **Critical** | `81 – 100` |

### FR-4 — Dashboard KPIs & 8 Required Views (`app.py`)

#### Top-of-Page KPIs (All 6 Mandatory)
1. `Total Users`
2. `Total Logs`
3. `Rule Flags`
4. `ML Anomalies`
5. `Critical Risk` (count of events scoring `81–100`)
6. `Best Algorithm`

#### 8 Required Views (All Mandatory)
1. **Raw Logs** — Filterable 11-column log listing + risk score/level + CSV export.
2. **User Activity Summary** — Per-user behavioral aggregation (events, logins, failed logins, avg session, files, transfer MB, rule hits, ML hits, peak/avg risk).
3. **Rule-Based Flags** — Active Layer 1 policy summary, per-rule trigger chart, and flagged events table with reasons.
4. **ML Anomalies** — Selected best model summary, Layer 1 vs Layer 2 overlap counts, SMOTE & artifact status, and ML-flagged events table.
5. **Charts** — **Risk Score Histogram** (0–100 with tier thresholds) + **Behavioral Scatter Plot** (interactive feature axes).
6. **EDA** — Dataset shape (`rows × cols`), missing values profile, descriptive statistics, feature correlation, and **class balance** (before vs after SMOTE + held-out test set).
7. **Model Comparison** — 3-algorithm metrics comparison table (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Selected), grouped comparison bar chart, and **Confusion Matrix** heatmap.
8. **Intelligent Risk Ranking** — Risk level distribution chart/counts, **Top 100 High-Risk Events**, and **Top 10 Riskiest Users**.

### FR-5 — UI / UX Quality Standards (Locked Design Bar)
- **Visual System:** Clean enterprise Zinc/Neutral *shadcn-admin* aesthetic (`#F8F9FA` canvas, `#FFFFFF` bordered cards, `#18181B` primary ink, semantic Emerald/Amber/Orange/Red status pills, `Inter` + `JetBrains Mono` typography). No generic neon/gradient AI slop.
- **Navigation Shell:** Grouped dashboard sidebar navigation (`Overview & Logs`, `Detection Layers`, `Analytics & Risk`) with smooth `280ms` animated collapse/expand between `262px` full sidebar and `68px` icon rail — **never disappears completely**, with pixel-locked X/Y icon alignment and identical active-pill styling across both modes.
- **Table Pagination:** Every table/listing MUST include pagination (`Showing X–Y of Z rows`, rows-per-page selector, `« / Prev / Page X of Y / Next / »`) and auto-reset to Page 1 on filter or dataset change.

---

## 5. Non-Functional Requirements & Runtime Contract

- **Exact Client Launch Command (Ubuntu VM):**
  ```bash
  cd /home/asmarina/Documents/insider-threat-detection/insider-threat-detection
  source venv/bin/activate
  python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
  ```
- **Access URL:** `http://localhost:8501` via VirtualBox port forwarding (`Host 8501 -> Guest 8501`).
- **Cost:** **RM 0 / 100% Free** (strictly open-source Python packages only).
- **Performance:** Full 5,000-log pipeline should finish in `< 3s` and 10,000-log pipeline in `< 5s` on standard VM hardware.
- **Offline Safety:** Must operate fully offline after initial `pip install -r requirements.txt` (graceful font/icon fallbacks if no internet access).

---

## 6. Out of Scope (Strict Guardrails)

Do **NOT** add or introduce the following unless explicitly approved by the client as a new phase/change request:
- Installing full Wazuh Manager / Wazuh Indexer / Docker stack.
- Paid third-party APIs, cloud databases, Wazuh Cloud, or paid SMS/alert gateways.
- Removing or renaming any of the 11 canonical CSV columns.
- Changing Layer 1 rule thresholds or Risk Level boundaries (`30 / 60 / 80`) without explicit client approval.
- Removing any of the 6 top KPIs, 8 required views, 3 ML algorithms, SMOTE training-only constraint, or `joblib` artifact persistence.
- Adding authentication/login walls that block direct `http://localhost:8501` demo access.

---

## 7. Change Control Checklist (Mandatory Before Every Commit)

Before committing any future change, verify all 8 gates:
- [ ] **Schema intact:** All 11 CSV columns preserved across Synthetic, CSV, and Wazuh parser.
- [ ] **Layer 1 intact:** Exact 4 rule thresholds unchanged (`>=4`, `>=150`, `>=60`, `>=300 & >=80`).
- [ ] **Layer 2 intact:** 4 numeric features, 70/30 split, SMOTE on train set only, 3 algorithms compared, best auto-selected by F1/ROC-AUC, artifacts saved to `artifacts/`.
- [ ] **Risk scoring intact:** 0–100 score with exact tiers (`<=30`, `31–60`, `61–80`, `81–100`).
- [ ] **6 KPIs + 8 Views intact:** Every KPI and every view's required charts/tables remain present and functional.
- [ ] **UI quality intact:** Sidebar smoothly animates `262px <-> 68px` with 0px icon shift, all listings paginated, zero horizontal table clipping at `1440×900`.
- [ ] **Tests pass:** `streamlit.testing.v1.AppTest` passes with zero exceptions across all 8 views + data sources.
- [ ] **VM command works:** `python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501` starts cleanly with zero new paid dependencies.
