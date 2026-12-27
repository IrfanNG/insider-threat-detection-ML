"""An Intelligent System for Insider Threat Detection Using Machine Learning.

Streamlit web application combining:
- Layer 1: Rule-based insider threat detection
- Layer 2: Machine learning anomaly detection (SMOTE + Isolation Forest, One-Class SVM, K-Means)
- Intelligent Risk Scoring (0–100: Low, Medium, High, Critical)
- 3 Data Inputs: Synthetic Log Generator, CSV Upload, Wazuh JSON Parser
- 8 Interactive Dashboard Tabs + 6 Top-Level KPIs
"""

from __future__ import annotations

import os
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml_engine import DEFAULT_ARTIFACTS_DIR, run_ml_pipeline
from utils import (
    EXPECTED_COLUMNS,
    NUMERIC_FEATURES,
    RISK_LEVEL_ORDER,
    apply_rule_based_detection,
    clean_logs,
    compute_eda_summary,
    compute_intelligent_risk_scores,
    generate_synthetic_logs,
    get_rule_breakdown,
    get_top_riskiest_users,
    load_csv_logs,
    summarize_user_activity,
)
from wazuh_parser import parse_wazuh_json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "sample_logs.csv")
WAZUH_SAMPLE_PATH = os.path.join(BASE_DIR, "wazuh_sample.json")

RISK_COLORS = {
    "Low": "#2ecc71",
    "Medium": "#f39c12",
    "High": "#e67e22",
    "Critical": "#e74c3c",
}


def _supports_width_stretch() -> bool:
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        return (parts[0], parts[1]) >= (1, 50)
    except Exception:
        return False


STRETCH_KW: Dict[str, Any] = {"width": "stretch"} if _supports_width_stretch() else {"use_container_width": True}

st.set_page_config(
    page_title="An Intelligent System for Insider Threat Detection Using Machine Learning",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def execute_full_pipeline(raw_df: pd.DataFrame, source_label: str) -> None:
    """Run cleaning -> Layer 1 rules -> Layer 2 ML -> Intelligent Risk Scoring and store in session state."""
    cleaned = clean_logs(raw_df)
    with_rules = apply_rule_based_detection(cleaned)
    with_ml, ml_report = run_ml_pipeline(with_rules, artifacts_dir=DEFAULT_ARTIFACTS_DIR)
    scored_df = compute_intelligent_risk_scores(with_ml)
    user_summary = summarize_user_activity(scored_df)

    st.session_state["df"] = scored_df
    st.session_state["user_summary"] = user_summary
    st.session_state["ml_report"] = ml_report
    st.session_state["source_label"] = source_label
    st.session_state["data_loaded"] = True


def render_confusion_matrix_figure(cm: list, algo_name: str) -> go.Figure:
    """Create an annotated Plotly heatmap for a 2x2 confusion matrix."""
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN: {tn}", f"FP: {fp}"],
        [f"FN: {fn}", f"TP: {tp}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal (0)", "Predicted Anomaly (1)"],
            y=["Actual Normal (0)", "Actual Anomaly (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {algo_name} (30% Test Set)",
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis={"autorange": "reversed"},
        height=380,
    )
    return fig


# --- Page Header ---
st.title("An Intelligent System for Insider Threat Detection Using Machine Learning")
st.caption(
    "Dual-layer detection engine combining Rule-Based Analysis (Layer 1), "
    "Machine Learning with SMOTE (Layer 2), and 0–100 Intelligent Risk Scoring."
)

# --- Sidebar: Data Input ---
uploader_key = st.session_state.get("uploader_key", 0)

with st.sidebar:
    st.header("Data Input")
    input_mode = st.radio(
        "Select Data Source",
        options=["Generate Synthetic Logs", "Upload CSV", "Upload Wazuh JSON"],
        index=0,
    )

    if input_mode == "Generate Synthetic Logs":
        num_logs = st.slider(
            "Number of Synthetic Logs",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=500,
            help="Generates logs across 200 users with ~9% injected insider-threat anomalies.",
        )
        seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)
        st.caption("Configuration: 200 users · ~9% injected anomalies")

        if st.button("Generate & Run Analysis", type="primary", **STRETCH_KW):
            with st.spinner("Generating synthetic logs & running dual-layer ML pipeline..."):
                synth_df = generate_synthetic_logs(
                    num_logs=num_logs,
                    num_users=200,
                    anomaly_ratio=0.09,
                    seed=int(seed),
                )
                execute_full_pipeline(
                    synth_df,
                    source_label=f"Synthetic Logs ({num_logs:,} rows, 200 users, ~9% anomalies)",
                )
            st.rerun()

    elif input_mode == "Upload CSV":
        st.caption("Required 11 columns: " + ", ".join(EXPECTED_COLUMNS))
        uploaded_csv = st.file_uploader(
            "Upload Log CSV",
            type=["csv"],
            key=f"csv_uploader_{uploader_key}",
        )
        if uploaded_csv is not None:
            if st.button("Analyze Uploaded CSV", type="primary", **STRETCH_KW):
                try:
                    with st.spinner("Validating CSV & running dual-layer ML pipeline..."):
                        raw_csv = load_csv_logs(uploaded_csv)
                        execute_full_pipeline(raw_csv, source_label=f"Uploaded CSV ({uploaded_csv.name})")
                    st.rerun()
                except Exception as exc:
                    st.error(f"CSV Error: {exc}")

        if os.path.exists(SAMPLE_CSV_PATH):
            if st.button("Load Bundled Sample CSV", **STRETCH_KW):
                with st.spinner("Loading sample CSV & running dual-layer ML pipeline..."):
                    raw_sample = load_csv_logs(SAMPLE_CSV_PATH)
                    execute_full_pipeline(raw_sample, source_label="Bundled Sample CSV (data/sample_logs.csv)")
                st.rerun()

    else:  # Upload Wazuh JSON
        st.caption("Parses Wazuh JSON alerts into the 11-column schema without installing Wazuh.")
        uploaded_json = st.file_uploader(
            "Upload Wazuh JSON / NDJSON",
            type=["json", "jsonl", "log"],
            key=f"wazuh_uploader_{uploader_key}",
        )
        if uploaded_json is not None:
            if st.button("Parse & Analyze Wazuh JSON", type="primary", **STRETCH_KW):
                try:
                    with st.spinner("Parsing Wazuh alerts & running dual-layer ML pipeline..."):
                        wazuh_df = parse_wazuh_json(uploaded_json)
                        execute_full_pipeline(wazuh_df, source_label=f"Wazuh JSON ({uploaded_json.name})")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Wazuh JSON Error: {exc}")

        if os.path.exists(WAZUH_SAMPLE_PATH):
            if st.button("Load Sample Wazuh JSON", type="primary" if uploaded_json is None else "secondary", **STRETCH_KW):
                with st.spinner("Loading wazuh_sample.json & running dual-layer ML pipeline..."):
                    wazuh_demo = parse_wazuh_json(WAZUH_SAMPLE_PATH)
                    execute_full_pipeline(wazuh_demo, source_label="Sample Wazuh JSON (wazuh_sample.json)")
                st.rerun()

    st.divider()
    if st.button("Clear Data", **STRETCH_KW):
        for key in ["df", "user_summary", "ml_report", "source_label", "data_loaded"]:
            st.session_state.pop(key, None)
        st.session_state["manually_cleared"] = True
        st.session_state["uploader_key"] = uploader_key + 1
        st.rerun()

    if st.session_state.get("data_loaded"):
        st.success(f"Active Dataset:\n{st.session_state['source_label']}")
        meta = st.session_state["ml_report"]["metadata"]
        st.caption(f"Artifacts saved to `artifacts/` ({meta['trained_at_utc']})")

# Auto-load default 5,000 synthetic logs on initial launch (unless user clicked Clear Data)
if not st.session_state.get("data_loaded") and not st.session_state.get("manually_cleared", False):
    with st.spinner("Initializing default 5,000 synthetic logs & training ML models..."):
        default_df = generate_synthetic_logs(num_logs=5000, num_users=200, anomaly_ratio=0.09, seed=42)
        execute_full_pipeline(
            default_df,
            source_label="Synthetic Logs (5,000 rows, 200 users, ~9% anomalies)",
        )

if not st.session_state.get("data_loaded"):
    st.info(
        "No dataset currently loaded. Use the sidebar to **Generate Synthetic Logs**, "
        "**Upload CSV**, or **Load/Upload Wazuh JSON**."
    )
    st.stop()

# Reset manual clear flag once data is active
st.session_state["manually_cleared"] = False

df: pd.DataFrame = st.session_state["df"]
user_summary: pd.DataFrame = st.session_state["user_summary"]
ml_report: Dict[str, Any] = st.session_state["ml_report"]
metadata: Dict[str, Any] = ml_report["metadata"]
comparison_df: pd.DataFrame = ml_report["comparison_df"]

# --- Top-of-Page KPIs (6 Metrics) ---
total_users = int(df["user_id"].nunique())
total_logs = int(len(df))
rule_flags_count = int(df["rule_flag"].sum())
ml_anomalies_count = int(df["ml_anomaly"].sum())
critical_risk_count = int((df["risk_level"] == "Critical").sum())
best_algorithm = str(ml_report["best_algorithm"])

k1, k2, k3, k4, k5, k6 = st.columns([1, 1, 1, 1, 1, 1.45])
k1.metric("Total Users", f"{total_users:,}")
k2.metric("Total Logs", f"{total_logs:,}")
k3.metric("Rule Flags", f"{rule_flags_count:,}")
k4.metric("ML Anomalies", f"{ml_anomalies_count:,}")
k5.metric("Critical Risk", f"{critical_risk_count:,}")
k6.metric("Best Algorithm", best_algorithm)

st.divider()

# --- 8 Dashboard Tabs ---
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
    [
        "1. Raw Logs",
        "2. User Activity Summary",
        "3. Rule-Based Flags",
        "4. ML Anomalies",
        "5. Charts",
        "6. EDA",
        "7. Model Comparison",
        "8. Intelligent Risk Ranking",
    ]
)

# ==================== TAB 1: RAW LOGS ====================
with tab1:
    st.subheader("Raw Security Logs")
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        user_filter = st.text_input("Filter by User ID", placeholder="e.g. USR001", key="raw_user_filter")
    with fcol2:
        event_options = ["All"] + sorted(df["event_type"].unique().tolist())
        event_filter = st.selectbox("Event Type", options=event_options, key="raw_event_filter")
    with fcol3:
        risk_filter = st.multiselect(
            "Risk Level",
            options=RISK_LEVEL_ORDER,
            default=RISK_LEVEL_ORDER,
            key="raw_risk_filter",
        )

    filtered_raw = df.copy()
    if user_filter.strip():
        filtered_raw = filtered_raw[
            filtered_raw["user_id"].str.contains(user_filter.strip(), case=False, na=False)
        ]
    if event_filter != "All":
        filtered_raw = filtered_raw[filtered_raw["event_type"] == event_filter]
    if risk_filter:
        filtered_raw = filtered_raw[filtered_raw["risk_level"].isin(risk_filter)]

    display_raw_cols = EXPECTED_COLUMNS + ["risk_score", "risk_level"]
    st.dataframe(filtered_raw[display_raw_cols], **STRETCH_KW, hide_index=True)
    st.caption(f"Showing {len(filtered_raw):,} of {len(df):,} log entries")

    csv_export = filtered_raw[EXPECTED_COLUMNS].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Logs (11-Column CSV)",
        data=csv_export,
        file_name="insider_threat_logs.csv",
        mime="text/csv",
    )

# ==================== TAB 2: USER ACTIVITY SUMMARY ====================
with tab2:
    st.subheader("User Activity Summary")
    search_user = st.text_input("Search User ID", placeholder="e.g. USR012", key="summary_user_search")
    summary_view = user_summary.copy()
    if search_user.strip():
        summary_view = summary_view[
            summary_view["user_id"].str.contains(search_user.strip(), case=False, na=False)
        ]

    st.dataframe(summary_view, **STRETCH_KW, hide_index=True)
    st.caption(f"Showing {len(summary_view):,} of {len(user_summary):,} users (sorted by highest risk)")

# ==================== TAB 3: RULE-BASED FLAGS ====================
with tab3:
    st.subheader("Layer 1: Rule-Based Detection Flags")
    st.markdown(
        """
        **Active Layer 1 Rules** (event is flagged if any condition matches):
        - `failed_login_count >= 4`
        - `data_transfer_mb >= 150`
        - `file_access_count >= 60`
        - `session_duration_minutes >= 300` **AND** `data_transfer_mb >= 80`
        """
    )

    rule_breakdown_df = get_rule_breakdown(df)
    rb_col1, rb_col2 = st.columns([1, 2])
    with rb_col1:
        st.dataframe(rule_breakdown_df, **STRETCH_KW, hide_index=True)
    with rb_col2:
        fig_rules = px.bar(
            rule_breakdown_df,
            x="Flagged Events",
            y="Rule",
            orientation="h",
            title="Rule Trigger Breakdown",
            color="Flagged Events",
            color_continuous_scale="OrRd",
        )
        fig_rules.update_layout(height=280, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_rules, **STRETCH_KW)

    flagged_rules_df = df[df["rule_flag"] == 1].sort_values("risk_score", ascending=False)
    if not flagged_rules_df.empty:
        rule_cols = [
            "timestamp",
            "user_id",
            "event_type",
            "failed_login_count",
            "file_access_count",
            "session_duration_minutes",
            "data_transfer_mb",
            "rule_reasons",
            "risk_score",
            "risk_level",
        ]
        st.dataframe(flagged_rules_df[rule_cols], **STRETCH_KW, hide_index=True)
        st.caption(f"Total Layer 1 rule-flagged logs: {len(flagged_rules_df):,}")
    else:
        st.success("No logs triggered Layer 1 rule thresholds.")

# ==================== TAB 4: ML ANOMALIES ====================
with tab4:
    st.subheader("Layer 2: Machine Learning Anomaly Detection")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Best Model", best_algorithm)
    m2.metric("Best F1-Score (Test)", f"{metadata['best_f1']:.4f}")
    m3.metric("Best ROC-AUC (Test)", f"{metadata['best_roc_auc']:.4f}")
    m4.metric("ML Anomaly Rate", f"{(ml_anomalies_count / max(total_logs, 1)) * 100:.2f}%")

    st.info(
        f"**Training Setup:** 70% Train ({metadata['train_size']:,}) / 30% Test ({metadata['test_size']:,}) · "
        f"**Label Source:** {metadata['label_source']} · **SMOTE:** {metadata['smote_note']} · "
        f"**Artifacts Saved:** `artifacts/best_model.joblib`, `scaler.joblib`, `all_models.joblib`, `metadata.joblib`"
    )

    # Layer 1 vs Layer 2 Overlap Breakdown
    both_flagged = int(((df["rule_flag"] == 1) & (df["ml_anomaly"] == 1)).sum())
    ml_only = int(((df["rule_flag"] == 0) & (df["ml_anomaly"] == 1)).sum())
    rule_only = int(((df["rule_flag"] == 1) & (df["ml_anomaly"] == 0)).sum())
    neither = int(((df["rule_flag"] == 0) & (df["ml_anomaly"] == 0)).sum())

    ov1, ov2, ov3, ov4 = st.columns(4)
    ov1.metric("Both Rule + ML Flagged", f"{both_flagged:,}")
    ov2.metric("ML-Only Anomalies", f"{ml_only:,}")
    ov3.metric("Rule-Only Flags", f"{rule_only:,}")
    ov4.metric("Normal (Neither)", f"{neither:,}")

    ml_flagged_df = df[df["ml_anomaly"] == 1].sort_values("ml_anomaly_score", ascending=False)
    if not ml_flagged_df.empty:
        ml_cols = [
            "timestamp",
            "user_id",
            "event_type",
            "file_access_count",
            "failed_login_count",
            "session_duration_minutes",
            "data_transfer_mb",
            "ml_anomaly_score",
            "rule_flag",
            "risk_score",
            "risk_level",
        ]
        st.dataframe(ml_flagged_df[ml_cols], **STRETCH_KW, hide_index=True)
        st.caption(f"Total ML-detected anomalies: {len(ml_flagged_df):,}")
    else:
        st.success("No anomalies flagged by the selected ML model.")

# ==================== TAB 5: CHARTS ====================
with tab5:
    st.subheader("Risk Score & Behavioral Visualizations")

    # 1. Risk Score Histogram
    fig_hist = px.histogram(
        df,
        x="risk_score",
        nbins=40,
        color="risk_level",
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        color_discrete_map=RISK_COLORS,
        title="Risk Score Distribution Histogram (0–100)",
        labels={"risk_score": "Intelligent Risk Score", "count": "Log Count", "risk_level": "Risk Level"},
    )
    for boundary, label in [(30, "Medium (31)"), (60, "High (61)"), (80, "Critical (81)")]:
        fig_hist.add_vline(
            x=boundary,
            line_dash="dash",
            line_color="gray",
            annotation_text=label,
            annotation_position="top",
        )
    fig_hist.update_layout(height=420, barmode="stack")
    st.plotly_chart(fig_hist, **STRETCH_KW)

    st.divider()

    # 2. Behavioral Scatter Plot
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        x_feat = st.selectbox("X-Axis Feature", options=NUMERIC_FEATURES, index=3, key="scatter_x")
    with sc2:
        y_feat = st.selectbox("Y-Axis Feature", options=NUMERIC_FEATURES, index=0, key="scatter_y")
    with sc3:
        color_by = st.selectbox(
            "Color Points By",
            options=["risk_level", "ml_anomaly", "rule_flag"],
            index=0,
            key="scatter_color",
        )

    scatter_df = df.copy()
    if color_by in ("ml_anomaly", "rule_flag"):
        scatter_df[color_by] = scatter_df[color_by].map({0: "Normal (0)", 1: "Flagged (1)"})
        color_map = {"Normal (0)": "#3498db", "Flagged (1)": "#e74c3c"}
        cat_orders = None
    else:
        color_map = RISK_COLORS
        cat_orders = {"risk_level": RISK_LEVEL_ORDER}

    # Subsample slightly if > 6000 rows so browser rendering stays silky smooth in VirtualBox
    if len(scatter_df) > 6000:
        scatter_plot_df = pd.concat(
            [
                scatter_df[scatter_df["risk_level"].isin(["High", "Critical"])],
                scatter_df[~scatter_df["risk_level"].isin(["High", "Critical"])].sample(
                    n=min(4000, int((~scatter_df["risk_level"].isin(["High", "Critical"])).sum())),
                    random_state=42,
                ),
            ]
        )
    else:
        scatter_plot_df = scatter_df

    fig_scatter = px.scatter(
        scatter_plot_df,
        x=x_feat,
        y=y_feat,
        color=color_by,
        size="risk_score",
        size_max=16,
        opacity=0.72,
        category_orders=cat_orders,
        color_discrete_map=color_map,
        hover_data=[
            "user_id",
            "event_type",
            "failed_login_count",
            "session_duration_minutes",
            "risk_score",
            "rule_reasons",
        ],
        title=f"Behavioral Scatter Plot: {x_feat} vs {y_feat}",
    )
    fig_scatter.update_layout(height=480)
    st.plotly_chart(fig_scatter, **STRETCH_KW)

# ==================== TAB 6: EDA ====================
with tab6:
    st.subheader("Exploratory Data Analysis (EDA)")

    shape, missing_df, stats_df = compute_eda_summary(df)
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Rows", f"{shape[0]:,}")
    e2.metric("Schema Columns", f"{shape[1]}")
    e3.metric("Total Missing Cells", f"{int(missing_df['Missing Count'].sum()):,}")
    e4.metric("Unique Log Sources", f"{df['log_source'].nunique()}")

    eda_left, eda_right = st.columns(2)
    with eda_left:
        st.markdown("#### Missing Values & Data Types")
        st.dataframe(missing_df, **STRETCH_KW, hide_index=True)

    with eda_right:
        st.markdown("#### Descriptive Statistics (4 ML Numeric Features)")
        st.dataframe(stats_df, **STRETCH_KW, hide_index=True)

    st.divider()
    st.markdown("#### Class Balance (Original vs SMOTE on Training Set)")

    cb = metadata["class_balance"]
    balance_df = pd.DataFrame(
        [
            {"Stage": "Full Dataset", "Class": "Normal (0)", "Count": cb["full_normal"]},
            {"Stage": "Full Dataset", "Class": "Anomaly (1)", "Count": cb["full_anomaly"]},
            {"Stage": "Train (Before SMOTE)", "Class": "Normal (0)", "Count": cb["train_before_normal"]},
            {"Stage": "Train (Before SMOTE)", "Class": "Anomaly (1)", "Count": cb["train_before_anomaly"]},
            {"Stage": "Train (After SMOTE)", "Class": "Normal (0)", "Count": cb["train_after_normal"]},
            {"Stage": "Train (After SMOTE)", "Class": "Anomaly (1)", "Count": cb["train_after_anomaly"]},
            {"Stage": "Test Set (30% Untouched)", "Class": "Normal (0)", "Count": cb["test_normal"]},
            {"Stage": "Test Set (30% Untouched)", "Class": "Anomaly (1)", "Count": cb["test_anomaly"]},
        ]
    )

    cb_col1, cb_col2 = st.columns([2, 1])
    with cb_col1:
        fig_bal = px.bar(
            balance_df,
            x="Stage",
            y="Count",
            color="Class",
            barmode="group",
            color_discrete_map={"Normal (0)": "#3498db", "Anomaly (1)": "#e74c3c"},
            title="Class Balance Across Split & SMOTE Resampling",
            text_auto=True,
        )
        fig_bal.update_layout(height=360)
        st.plotly_chart(fig_bal, **STRETCH_KW)
    with cb_col2:
        corr = df[NUMERIC_FEATURES].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr.update_layout(height=360)
        st.plotly_chart(fig_corr, **STRETCH_KW)

# ==================== TAB 7: MODEL COMPARISON ====================
with tab7:
    st.subheader("Machine Learning Model Comparison (30% Test Set)")

    st.success(
        f"**Auto-Selected Best Algorithm:** {best_algorithm} "
        f"(F1-Score: **{metadata['best_f1']:.4f}**, ROC-AUC: **{metadata['best_roc_auc']:.4f}**)"
    )

    st.dataframe(comparison_df, **STRETCH_KW, hide_index=True)

    mc_left, mc_right = st.columns(2)
    with mc_left:
        melted = comparison_df.melt(
            id_vars=["Algorithm"],
            value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="Algorithm",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
            title="3-Algorithm Performance Comparison",
            text_auto=".2f",
        )
        fig_comp.update_layout(height=420)
        st.plotly_chart(fig_comp, **STRETCH_KW)

    with mc_right:
        algo_names = comparison_df["Algorithm"].tolist()
        selected_cm_algo = st.selectbox(
            "Inspect Confusion Matrix for Algorithm",
            options=algo_names,
            index=0,
            key="cm_algo_select",
        )
        cm = ml_report["confusion_matrices"][selected_cm_algo]
        fig_cm = render_confusion_matrix_figure(cm, selected_cm_algo)
        st.plotly_chart(fig_cm, **STRETCH_KW)

    st.caption(
        "Saved joblib artifacts in `artifacts/`: "
        + ", ".join(os.path.basename(p) for p in ml_report["artifact_paths"].values())
    )

# ==================== TAB 8: INTELLIGENT RISK RANKING ====================
with tab8:
    st.subheader("Intelligent Risk Ranking & Prioritization")

    risk_counts = (
        df["risk_level"]
        .value_counts()
        .reindex(RISK_LEVEL_ORDER, fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Level", "Count"]

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Low (≤30)", f"{int(risk_counts.loc[risk_counts['Risk Level'] == 'Low', 'Count'].iloc[0]):,}")
    r2.metric("Medium (31–60)", f"{int(risk_counts.loc[risk_counts['Risk Level'] == 'Medium', 'Count'].iloc[0]):,}")
    r3.metric("High (61–80)", f"{int(risk_counts.loc[risk_counts['Risk Level'] == 'High', 'Count'].iloc[0]):,}")
    r4.metric("Critical (81–100)", f"{int(risk_counts.loc[risk_counts['Risk Level'] == 'Critical', 'Count'].iloc[0]):,}")

    dist_col1, dist_col2 = st.columns(2)
    with dist_col1:
        fig_dist = px.bar(
            risk_counts,
            x="Risk Level",
            y="Count",
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk Level": RISK_LEVEL_ORDER},
            title="Risk Level Distribution (Count)",
            text_auto=True,
        )
        fig_dist.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_dist, **STRETCH_KW)

    with dist_col2:
        top_10_users = get_top_riskiest_users(user_summary, top_n=10)
        fig_top_users = px.bar(
            top_10_users.sort_values("user_risk_index", ascending=True),
            x="user_risk_index",
            y="user_id",
            orientation="h",
            color="max_risk_score",
            color_continuous_scale="Reds",
            title="Top 10 Riskiest Users (User Risk Index)",
            labels={"user_risk_index": "User Risk Index", "user_id": "User ID"},
            text_auto=".1f",
        )
        fig_top_users.update_layout(height=360)
        st.plotly_chart(fig_top_users, **STRETCH_KW)

    st.markdown("#### Top 10 Riskiest Users")
    st.dataframe(top_10_users, **STRETCH_KW, hide_index=True)

    st.markdown("#### Top 100 High-Risk Events")
    top_100_events = df.sort_values(
        by=["risk_score", "ml_anomaly_score"],
        ascending=False,
    ).head(100)
    top_event_cols = [
        "timestamp",
        "user_id",
        "event_type",
        "risk_score",
        "risk_level",
        "rule_flag",
        "ml_anomaly",
        "ml_anomaly_score",
        "data_transfer_mb",
        "file_access_count",
        "failed_login_count",
        "session_duration_minutes",
        "destination",
        "rule_reasons",
    ]
    st.dataframe(top_100_events[top_event_cols], **STRETCH_KW, hide_index=True)

st.divider()
st.caption(
    "An Intelligent System for Insider Threat Detection Using Machine Learning | "
    "Streamlit · Scikit-learn · Imbalanced-learn (SMOTE) · Plotly"
)
