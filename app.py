"""An Intelligent System for Insider Threat Detection Using Machine Learning.

Streamlit web application styled with a restrained Zinc/Neutral shadcn-admin
design system, combining:
- Layer 1: Rule-based insider threat detection
- Layer 2: Machine learning anomaly detection (SMOTE + Isolation Forest, One-Class SVM, K-Means)
- Intelligent Risk Scoring (0–100: Low, Medium, High, Critical)
- 3 Data Inputs: Synthetic Log Generator, CSV Upload, Wazuh JSON Parser
- 8 Interactive Dashboard Tabs + 6 Top-Level KPIs
"""

from __future__ import annotations

import html
import os
from typing import Any, Dict, List, Tuple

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

# Restrained Zinc/Neutral + Semantic Status Palette (shadcn-admin inspired)
ZINC_950 = "#09090B"
ZINC_900 = "#18181B"
ZINC_700 = "#3F3F46"
ZINC_500 = "#71717A"
ZINC_300 = "#D4D4D8"
ZINC_200 = "#E4E4E7"
ZINC_100 = "#F4F4F5"
ZINC_50 = "#FAFAFA"

RISK_COLORS = {
    "Low": "#10B981",       # Emerald-500
    "Medium": "#D97706",    # Amber-600
    "High": "#EA580C",      # Orange-600
    "Critical": "#DC2626",  # Red-600
}

CHART_PALETTE = [
    "#18181B",  # Zinc-900
    "#10B981",  # Emerald-500
    "#D97706",  # Amber-600
    "#6366F1",  # Indigo-500 (restrained accent)
    "#71717A",  # Zinc-500
]

# Crisp 16px Lucide-style inline SVGs (zero emoji glyph dependency)
ICONS = {
    "users": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "logs": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "flag": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>',
    "cpu": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "alert": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "award": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
}


def _supports_width_stretch() -> bool:
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        return (parts[0], parts[1]) >= (1, 50)
    except Exception:
        return False


STRETCH_KW: Dict[str, Any] = {"width": "stretch"} if _supports_width_stretch() else {"use_container_width": True}

st.set_page_config(
    page_title="Insider Threat Detection — ML Security Console",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_design_system() -> None:
    """Apply clean shadcn-admin Zinc/Neutral visual tokens and typography."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg: #FFFFFF;
            --fg: #09090B;
            --muted: #F4F4F5;
            --muted-fg: #71717A;
            --border: #E4E4E7;
            --primary: #18181B;
            --primary-fg: #FAFAFA;
            --sidebar-bg: #FAFAFA;
            --radius: 8px;
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: var(--fg);
            background-color: var(--bg);
            -webkit-font-smoothing: antialiased;
        }

        /* Clean up default Streamlit chrome */
        #MainMenu, footer, [data-testid="stStatusWidget"], .stDeployButton, [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 2.25rem !important;
        }

        /* Tight, intentional page container */
        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1480px;
        }

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {
            background-color: var(--sidebar-bg) !important;
            border-right: 1px solid var(--border) !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding-bottom: 12px;
            margin-bottom: 2px;
            border-bottom: 1px solid var(--border);
        }
        .sidebar-brand-icon {
            width: 32px;
            height: 32px;
            border-radius: 7px;
            background: var(--primary);
            color: var(--primary-fg);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .sidebar-brand-title {
            font-size: 13.5px;
            font-weight: 600;
            color: var(--fg);
            line-height: 1.2;
            letter-spacing: -0.015em;
        }
        .sidebar-brand-sub {
            font-size: 11px;
            color: var(--muted-fg);
            line-height: 1.3;
        }
        .sidebar-section-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--muted-fg);
            margin: 6px 0 8px 0;
        }
        .sidebar-status-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 11px 12px;
            margin-top: 10px;
        }
        .sidebar-status-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 10px;
            font-size: 11.5px;
            padding: 5px 0;
            border-bottom: 1px solid #F4F4F5;
        }
        .sidebar-status-row:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .sidebar-status-k {
            color: var(--muted-fg);
            flex-shrink: 0;
        }
        .sidebar-status-v {
            color: var(--fg);
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            text-align: right;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        /* Page header */
        .page-header {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-end;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 16px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--border);
        }
        .page-title {
            font-size: 22px;
            font-weight: 700;
            color: var(--fg);
            letter-spacing: -0.03em;
            line-height: 1.2;
            margin: 0;
        }
        .page-subtitle {
            font-size: 13px;
            color: var(--muted-fg);
            margin: 4px 0 0 0;
            line-height: 1.4;
        }
        .header-chips {
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }
        .mono-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 9px;
            border-radius: 6px;
            border: 1px solid var(--border);
            background: var(--sidebar-bg);
            color: #3F3F46;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            line-height: 1.2;
        }
        .mono-chip-dark {
            background: var(--primary);
            border-color: var(--primary);
            color: var(--primary-fg);
        }
        .dot-live {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }

        /* 6-card KPI grid (shadcn-admin style) */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }
        @media (max-width: 1180px) {
            .kpi-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 14px 16px;
            transition: border-color 0.15s ease;
        }
        .kpi-card:hover {
            border-color: #D4D4D8;
        }
        .kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
        }
        .kpi-label {
            font-size: 12px;
            font-weight: 500;
            color: var(--muted-fg);
        }
        .kpi-icon {
            color: #A1A1AA;
            display: flex;
            align-items: center;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: var(--fg);
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .kpi-value-algo {
            font-size: 18px;
            letter-spacing: -0.02em;
        }
        .kpi-value-danger {
            color: #DC2626;
        }
        .kpi-value-warn {
            color: #D97706;
        }
        .kpi-sub {
            margin-top: 6px;
            font-size: 11px;
            color: var(--muted-fg);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Section cards & panels */
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin: 4px 0 12px 0;
        }
        .panel-title {
            font-size: 15px;
            font-weight: 600;
            color: var(--fg);
            letter-spacing: -0.015em;
            margin: 0;
        }
        .panel-desc {
            font-size: 12.5px;
            color: var(--muted-fg);
            margin: 2px 0 0 0;
        }

        .kv-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            overflow: hidden;
            margin-bottom: 14px;
        }
        .kv-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 10px 14px;
            border-bottom: 1px solid var(--border);
            font-size: 12.5px;
        }
        .kv-row:last-child {
            border-bottom: none;
        }
        .kv-key {
            color: var(--muted-fg);
            font-weight: 500;
        }
        .kv-val {
            color: var(--fg);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            font-size: 12px;
        }

        /* Mini 4-column stat strip */
        .mini-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }
        .mini-card {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 12px 14px;
        }
        .mini-label {
            font-size: 11.5px;
            font-weight: 500;
            color: var(--muted-fg);
            margin-bottom: 4px;
        }
        .mini-val {
            font-size: 20px;
            font-weight: 700;
            color: var(--fg);
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }
        .mini-sub {
            font-size: 11px;
            color: var(--muted-fg);
            font-family: 'JetBrains Mono', monospace;
            margin-top: 3px;
        }

        /* Status badges */
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 11px;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            border: 1px solid transparent;
        }
        .badge-low { background: #ECFDF5; color: #047857; border-color: #A7F3D0; }
        .badge-medium { background: #FFFBEB; color: #B45309; border-color: #FDE68A; }
        .badge-high { background: #FFF7ED; color: #C2410C; border-color: #FED7AA; }
        .badge-critical { background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }
        .badge-neutral { background: #F4F4F5; color: #3F3F46; border-color: #E4E4E7; }

        /* Banner callout (restrained neutral border instead of loud blue/green boxes) */
        .notice-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 10px 14px;
            background: #FAFAFA;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            font-size: 12.5px;
            color: #3F3F46;
            margin-bottom: 16px;
        }
        .notice-bar strong {
            color: var(--fg);
        }

        /* Tabs styled cleanly like shadcn underline tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 0;
            margin-bottom: 18px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 38px;
            padding: 0 13px;
            font-size: 12.5px;
            font-weight: 500;
            color: var(--muted-fg);
            background: transparent;
            border-radius: 6px 6px 0 0;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: var(--fg);
            background: #F4F4F5;
        }
        .stTabs [aria-selected="true"] {
            color: var(--fg) !important;
            font-weight: 600 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: var(--primary) !important;
            height: 2px !important;
        }

        /* Buttons: Zinc-900 primary, subtle outline secondary */
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background-color: #18181B !important;
            color: #FAFAFA !important;
            border: 1px solid #18181B !important;
            border-radius: 6px !important;
            font-size: 12.5px !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.9rem !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: #27272A !important;
            border-color: #27272A !important;
        }
        .stButton > button[kind="secondary"],
        .stButton > button[data-testid="stBaseButton-secondary"],
        .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #18181B !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 6px !important;
            font-size: 12.5px !important;
            font-weight: 500 !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stButton > button[data-testid="stBaseButton-secondary"]:hover,
        .stDownloadButton > button:hover {
            background-color: #F4F4F5 !important;
            border-color: #D4D4D8 !important;
        }

        /* Sidebar navigation buttons (shadcn-admin style, flush-left & compact) */
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.35rem !important;
        }
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] {
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            border-radius: 6px !important;
            padding: 0.35rem 0.7rem !important;
            font-size: 13px !important;
            min-height: 34px !important;
            box-shadow: none !important;
        }
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] > div {
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
        }
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] span,
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] p {
            text-align: left !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #52525B !important;
            font-weight: 500 !important;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #F4F4F5 !important;
            color: #09090B !important;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            background-color: #EFEFF2 !important;
            border: 1px solid #E4E4E7 !important;
            color: #09090B !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
            background-color: #E4E4E7 !important;
            color: #09090B !important;
        }

        /* Restore centered solid action buttons inside Sidebar Data Source expander */
        section[data-testid="stSidebar"] [data-testid="stExpander"] {
            background: #FFFFFF !important;
            border: 1px solid var(--border) !important;
            border-radius: var(--radius) !important;
            margin-top: 10px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid^="stBaseButton-"] > div {
            justify-content: center !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid^="stBaseButton-"] span,
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid^="stBaseButton-"] p {
            text-align: center !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-primary"] {
            justify-content: center !important;
            text-align: center !important;
            background-color: #18181B !important;
            border: 1px solid #18181B !important;
            color: #FAFAFA !important;
            font-weight: 500 !important;
            font-size: 12.5px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-primary"]:hover {
            background-color: #27272A !important;
            border-color: #27272A !important;
            color: #FAFAFA !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-secondary"] {
            justify-content: center !important;
            text-align: center !important;
            background-color: #FFFFFF !important;
            border: 1px solid #E4E4E7 !important;
            color: #18181B !important;
            font-weight: 500 !important;
            font-size: 12.5px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #F4F4F5 !important;
            border-color: #D4D4D8 !important;
        }
        .sidebar-nav-group {
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #A1A1AA;
            margin: 0 !important;
            padding: 8px 0 2px 10px;
            line-height: 1.3;
            display: block;
        }
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            margin: 0 !important;
            padding: 0 !important;
            min-height: 0 !important;
            height: auto !important;
        }

        /* Clean dataframe frame */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: var(--radius);
            overflow: hidden;
        }

        /* Subtle footer */
        .app-footer {
            margin-top: 28px;
            padding-top: 14px;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            font-size: 11.5px;
            color: var(--muted-fg);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380, show_legend: bool = True) -> go.Figure:
    """Apply consistent Zinc/Neutral shadcn-admin chart styling to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        font={"family": "Inter, -apple-system, sans-serif", "size": 12, "color": ZINC_700},
        title={"font": {"size": 14, "color": ZINC_950}, "x": 0.0, "xanchor": "left", "y": 0.97},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 16, "r": 16, "t": 62 if show_legend else 46, "b": 28},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": ZINC_500},
            "title_text": "",
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": ZINC_200,
            "font": {"family": "Inter, sans-serif", "size": 12, "color": ZINC_950},
        },
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=ZINC_200,
        tickfont={"size": 11, "color": ZINC_500},
        title_font={"size": 11.5, "color": ZINC_500},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F4F4F5",
        gridwidth=1,
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont={"size": 11, "color": ZINC_500},
        title_font={"size": 11.5, "color": ZINC_500},
    )
    return fig


def render_kpi_grid(cards: List[Dict[str, str]]) -> None:
    """Render the 6 top-level KPI cards in a crisp shadcn-admin grid."""
    items_html = []
    for c in cards:
        val_cls = "kpi-value"
        if c.get("tone") == "danger":
            val_cls += " kpi-value-danger"
        elif c.get("tone") == "warn":
            val_cls += " kpi-value-warn"
        elif c.get("tone") == "algo":
            val_cls += " kpi-value-algo"

        items_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-top">'
            f'<span class="kpi-label">{html.escape(c["label"])}</span>'
            f'<span class="kpi-icon">{ICONS[c["icon"]]}</span>'
            f'</div>'
            f'<div class="{val_cls}" title="{html.escape(c["value"])}">{html.escape(c["value"])}</div>'
            f'<div class="kpi-sub">{html.escape(c["sub"])}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_mini_stats(items: List[Tuple[str, str, str, str]]) -> None:
    """Render a 4-column mini stat strip. Each tuple: (label, value, sub, color_hex)."""
    cards_html = []
    for label, value, sub, color in items:
        style_attr = f' style="color:{color};"' if color else ""
        cards_html.append(
            f'<div class="mini-card">'
            f'<div class="mini-label">{html.escape(label)}</div>'
            f'<div class="mini-val"{style_attr}>{html.escape(value)}</div>'
            f'<div class="mini-sub">{html.escape(sub)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="mini-grid-4">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_panel_header(title: str, desc: str = "", chip: str = "") -> None:
    """Render a crisp section header with optional right-aligned monospace formula chip."""
    chip_html = f'<span class="mono-chip">{html.escape(chip)}</span>' if chip else ""
    desc_html = f'<p class="panel-desc">{html.escape(desc)}</p>' if desc else ""
    st.markdown(
        f'<div class="panel-header"><div><h3 class="panel-title">{html.escape(title)}</h3>{desc_html}</div>{chip_html}</div>',
        unsafe_allow_html=True,
    )


def render_confusion_matrix_figure(cm: list, algo_name: str) -> go.Figure:
    """Create a refined neutral-slate Plotly heatmap for a 2x2 confusion matrix."""
    tn, fp = cm[0][0], cm[0][1]
    fn, tp = cm[1][0], cm[1][1]
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"TN<br><b>{tn:,}</b>", f"FP<br><b>{fp:,}</b>"],
        [f"FN<br><b>{fn:,}</b>", f"TP<br><b>{tp:,}</b>"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal (0)", "Predicted Anomaly (1)"],
            y=["Actual Normal (0)", "Actual Anomaly (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14, "family": "JetBrains Mono, monospace"},
            colorscale=[[0.0, "#F4F4F5"], [0.5, "#A1A1AA"], [1.0, "#18181B"]],
            showscale=False,
            xgap=4,
            ygap=4,
        )
    )
    fig = style_plotly(fig, height=360, show_legend=False)
    fig.update_layout(
        title={"text": f"Confusion Matrix — {algo_name}"},
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis={"autorange": "reversed", "showgrid": False},
        xaxis={"showgrid": False},
    )
    return fig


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


# Apply design system CSS
inject_design_system()

# Auto-load default 5,000 synthetic logs on initial launch (unless user clicked Clear Data)
if not st.session_state.get("data_loaded") and not st.session_state.get("manually_cleared", False):
    with st.spinner("Initializing default 5,000 synthetic logs & training ML models..."):
        default_df = generate_synthetic_logs(num_logs=5000, num_users=200, anomaly_ratio=0.09, seed=42)
        execute_full_pipeline(
            default_df,
            source_label="Synthetic (5,000 rows · 200 users)",
        )

NAV_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    (
        "Overview & Logs",
        [
            ("raw_logs", "Raw Logs"),
            ("user_summary", "User Activity Summary"),
            ("eda", "EDA"),
        ],
    ),
    (
        "Detection Layers",
        [
            ("rule_flags", "Rule-Based Flags"),
            ("ml_anomalies", "ML Anomalies"),
        ],
    ),
    (
        "Analytics & Risk",
        [
            ("charts", "Charts"),
            ("model_comparison", "Model Comparison"),
            ("risk_ranking", "Intelligent Risk Ranking"),
        ],
    ),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "raw_logs"

# --- Sidebar: Brand, Navigation Menu, Data Source Expander ---
uploader_key = st.session_state.get("uploader_key", 0)
data_is_loaded = bool(st.session_state.get("data_loaded"))

with st.sidebar:
    st.markdown(
        f'<div class="sidebar-brand">'
        f'<div class="sidebar-brand-icon">{ICONS["shield"]}</div>'
        f'<div><div class="sidebar-brand-title">Insider Threat ML</div>'
        f'<div class="sidebar-brand-sub">Dual-Layer Security Console</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    for group_label, items in NAV_GROUPS:
        st.markdown(f'<div class="sidebar-nav-group">{html.escape(group_label)}</div>', unsafe_allow_html=True)
        for page_id, page_label in items:
            is_active = st.session_state["active_page"] == page_id
            if st.button(
                page_label,
                key=f"nav_{page_id}",
                type="primary" if is_active else "secondary",
                **STRETCH_KW,
            ):
                st.session_state["active_page"] = page_id
                st.rerun()

    with st.expander("Data Source & Generator", expanded=not data_is_loaded):
        input_mode = st.radio(
            "Select Data Source",
            options=["Generate Synthetic Logs", "Upload CSV", "Upload Wazuh JSON"],
            index=0,
            label_visibility="collapsed",
        )

        if input_mode == "Generate Synthetic Logs":
            num_logs = st.slider(
                "Synthetic Log Volume",
                min_value=1000,
                max_value=10000,
                value=5000,
                step=500,
                help="Generates logs across 200 users with ~9% injected insider-threat anomalies.",
            )
            seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)
            st.caption("Cohort: 200 users · ~9% injected anomalies")

            if st.button("Generate & Run Pipeline", type="primary", **STRETCH_KW):
                with st.spinner("Generating logs & running ML pipeline..."):
                    synth_df = generate_synthetic_logs(
                        num_logs=num_logs,
                        num_users=200,
                        anomaly_ratio=0.09,
                        seed=int(seed),
                    )
                    execute_full_pipeline(
                        synth_df,
                        source_label=f"Synthetic ({num_logs:,} rows · 200 users)",
                    )
                st.rerun()

        elif input_mode == "Upload CSV":
            st.caption("Requires 11 standard schema columns.")
            uploaded_csv = st.file_uploader(
                "Upload Log CSV",
                type=["csv"],
                key=f"csv_uploader_{uploader_key}",
            )
            if uploaded_csv is not None:
                if st.button("Analyze Uploaded CSV", type="primary", **STRETCH_KW):
                    try:
                        with st.spinner("Validating CSV & running pipeline..."):
                            raw_csv = load_csv_logs(uploaded_csv)
                            execute_full_pipeline(raw_csv, source_label=f"CSV · {uploaded_csv.name}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"CSV Error: {exc}")

            if os.path.exists(SAMPLE_CSV_PATH):
                if st.button("Load Bundled Sample CSV", **STRETCH_KW):
                    with st.spinner("Loading sample CSV..."):
                        raw_sample = load_csv_logs(SAMPLE_CSV_PATH)
                        execute_full_pipeline(raw_sample, source_label="Sample CSV (65 rows)")
                    st.rerun()

        else:  # Upload Wazuh JSON
            st.caption("Parses Wazuh JSON/NDJSON into the 11-column schema without installing Wazuh.")
            uploaded_json = st.file_uploader(
                "Upload Wazuh JSON / NDJSON",
                type=["json", "jsonl", "log"],
                key=f"wazuh_uploader_{uploader_key}",
            )
            if uploaded_json is not None:
                if st.button("Parse & Analyze Wazuh JSON", type="primary", **STRETCH_KW):
                    try:
                        with st.spinner("Parsing Wazuh alerts & running pipeline..."):
                            wazuh_df = parse_wazuh_json(uploaded_json)
                            execute_full_pipeline(wazuh_df, source_label=f"Wazuh · {uploaded_json.name}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Wazuh JSON Error: {exc}")

            if os.path.exists(WAZUH_SAMPLE_PATH):
                if st.button(
                    "Load Sample Wazuh JSON",
                    type="primary" if uploaded_json is None else "secondary",
                    **STRETCH_KW,
                ):
                    with st.spinner("Parsing wazuh_sample.json..."):
                        wazuh_demo = parse_wazuh_json(WAZUH_SAMPLE_PATH)
                        execute_full_pipeline(wazuh_demo, source_label="Wazuh Sample (150 alerts)")
                    st.rerun()

        if st.button("Clear Data", **STRETCH_KW):
            for key in ["df", "user_summary", "ml_report", "source_label", "data_loaded"]:
                st.session_state.pop(key, None)
            st.session_state["manually_cleared"] = True
            st.session_state["uploader_key"] = uploader_key + 1
            st.rerun()

    if st.session_state.get("data_loaded"):
        meta_sb = st.session_state["ml_report"]["metadata"]
        smote_txt = "Applied" if meta_sb["smote_applied"] else "Skipped"
        st.markdown(
            f'<div class="sidebar-status-card">'
            f'<div class="sidebar-section-label" style="margin-top:0;">Active Run</div>'
            f'<div class="sidebar-status-row"><span class="sidebar-status-k">Dataset</span><span class="sidebar-status-v" title="{html.escape(st.session_state["source_label"])}">{html.escape(st.session_state["source_label"])}</span></div>'
            f'<div class="sidebar-status-row"><span class="sidebar-status-k">Split</span><span class="sidebar-status-v">70% / 30%</span></div>'
            f'<div class="sidebar-status-row"><span class="sidebar-status-k">SMOTE</span><span class="sidebar-status-v">{smote_txt}</span></div>'
            f'<div class="sidebar-status-row"><span class="sidebar-status-k">Artifacts</span><span class="sidebar-status-v">artifacts/*.joblib</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

if not st.session_state.get("data_loaded"):
    st.markdown(
        '<div class="page-header">'
        '<div><h1 class="page-title">An Intelligent System for Insider Threat Detection Using Machine Learning</h1>'
        '<p class="page-subtitle">No active dataset loaded. Open Data Source &amp; Generator in the sidebar to load data.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

st.session_state["manually_cleared"] = False

df: pd.DataFrame = st.session_state["df"]
user_summary: pd.DataFrame = st.session_state["user_summary"]
ml_report: Dict[str, Any] = st.session_state["ml_report"]
metadata: Dict[str, Any] = ml_report["metadata"]
comparison_df: pd.DataFrame = ml_report["comparison_df"]

# --- Compute Top-Level KPIs ---
total_users = int(df["user_id"].nunique())
total_logs = int(len(df))
rule_flags_count = int(df["rule_flag"].sum())
ml_anomalies_count = int(df["ml_anomaly"].sum())
critical_risk_count = int((df["risk_level"] == "Critical").sum())
best_algorithm = str(ml_report["best_algorithm"])

# --- Page Header ---
st.markdown(
    f'<div class="page-header">'
    f'<div><h1 class="page-title">An Intelligent System for Insider Threat Detection Using Machine Learning</h1>'
    f'<p class="page-subtitle">Dual-layer SIEM analytics — Rule-Based Layer 1, SMOTE-balanced ML Layer 2, and 0–100 Intelligent Risk Scoring.</p></div>'
    f'<div class="header-chips">'
    f'<span class="mono-chip"><span class="dot-live"></span> {html.escape(st.session_state["source_label"])}</span>'
    f'<span class="mono-chip mono-chip-dark">Best: {html.escape(best_algorithm)}</span>'
    f'</div></div>',
    unsafe_allow_html=True,
)

# --- Top 6 KPIs ---
render_kpi_grid(
    [
        {
            "label": "Total Users",
            "value": f"{total_users:,}",
            "sub": f"{int((user_summary['critical_events'] > 0).sum())} critical users",
            "icon": "users",
        },
        {
            "label": "Total Logs",
            "value": f"{total_logs:,}",
            "sub": f"{df['log_source'].nunique()} log sources",
            "icon": "logs",
        },
        {
            "label": "Rule Flags",
            "value": f"{rule_flags_count:,}",
            "sub": f"{(rule_flags_count / max(total_logs, 1)) * 100:.1f}% of logs",
            "icon": "flag",
            "tone": "warn",
        },
        {
            "label": "ML Anomalies",
            "value": f"{ml_anomalies_count:,}",
            "sub": f"{(ml_anomalies_count / max(total_logs, 1)) * 100:.1f}% of logs",
            "icon": "cpu",
        },
        {
            "label": "Critical Risk",
            "value": f"{critical_risk_count:,}",
            "sub": "Score 81–100",
            "icon": "alert",
            "tone": "danger",
        },
        {
            "label": "Best Algorithm",
            "value": best_algorithm,
            "sub": f"F1 {metadata['best_f1']:.2f} · AUC {metadata['best_roc_auc']:.2f}",
            "icon": "award",
            "tone": "algo",
        },
    ]
)

active_page = st.session_state.get("active_page", "raw_logs")

# ==================== VIEW 1: RAW LOGS ====================
if active_page == "raw_logs":
    render_panel_header(
        "Raw Security Logs",
        "Standardized 11-column log feed enriched with Intelligent Risk Score and Risk Level.",
        chip=f"{total_logs:,} entries",
    )

    fcol1, fcol2, fcol3 = st.columns([1.2, 1.0, 1.5])
    with fcol1:
        user_filter = st.text_input("Filter User ID", placeholder="e.g. USR001", key="raw_user_filter")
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
    st.dataframe(filtered_raw[display_raw_cols], **STRETCH_KW, hide_index=True, height=430)

    dl_col1, dl_col2 = st.columns([3, 1])
    with dl_col1:
        st.caption(f"Showing {len(filtered_raw):,} of {len(df):,} log records")
    with dl_col2:
        csv_export = filtered_raw[EXPECTED_COLUMNS].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export 11-Column CSV",
            data=csv_export,
            file_name="insider_threat_logs.csv",
            mime="text/csv",
            **STRETCH_KW,
        )

# ==================== VIEW 2: USER ACTIVITY SUMMARY ====================
elif active_page == "user_summary":
    render_panel_header(
        "User Activity Summary",
        "Per-user behavioral aggregates sorted by peak risk score and critical event count.",
        chip=f"{len(user_summary):,} users",
    )

    search_user = st.text_input("Search User ID", placeholder="e.g. USR012", key="summary_user_search")
    summary_view = user_summary.copy()
    if search_user.strip():
        summary_view = summary_view[
            summary_view["user_id"].str.contains(search_user.strip(), case=False, na=False)
        ]

    st.dataframe(summary_view, **STRETCH_KW, hide_index=True, height=460)
    st.caption(f"Displaying {len(summary_view):,} of {len(user_summary):,} tracked accounts")

# ==================== VIEW 3: RULE-BASED FLAGS ====================
elif active_page == "rule_flags":
    render_panel_header(
        "Layer 1: Rule-Based Detection",
        "Deterministic policy thresholds evaluated per event before ML scoring.",
        chip=f"{rule_flags_count:,} flagged",
    )

    rule_breakdown_df = get_rule_breakdown(df)
    rb_left, rb_right = st.columns([1.15, 1.85])
    with rb_left:
        rule_rows_html = "".join(
            f'<div class="kv-row">'
            f'<span class="kv-key">{html.escape(str(r["Rule"]))}</span>'
            f'<span class="kv-val">{int(r["Flagged Events"]):,}</span>'
            f'</div>'
            for _, r in rule_breakdown_df.iterrows()
        )
        st.markdown(
            f'<div class="kv-card">'
            f'<div class="kv-row" style="background:#FAFAFA;">'
            f'<span class="kv-key" style="color:#09090B;font-weight:600;">Active Policy Rule</span>'
            f'<span class="kv-val" style="color:#71717A;">Hits</span>'
            f'</div>'
            f'{rule_rows_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
    with rb_right:
        fig_rules = px.bar(
            rule_breakdown_df,
            x="Flagged Events",
            y="Rule",
            orientation="h",
            title="Rule Trigger Distribution",
            color_discrete_sequence=[ZINC_900],
            text_auto=True,
        )
        fig_rules = style_plotly(fig_rules, height=265, show_legend=False)
        fig_rules.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
        fig_rules.update_xaxes(showgrid=True, gridcolor="#F4F4F5")
        fig_rules.update_yaxes(showgrid=False)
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
        st.dataframe(flagged_rules_df[rule_cols], **STRETCH_KW, hide_index=True, height=380)
    else:
        st.info("No logs triggered Layer 1 rule thresholds.")

# ==================== VIEW 4: ML ANOMALIES ====================
elif active_page == "ml_anomalies":
    render_panel_header(
        "Layer 2: Machine Learning Anomaly Detection",
        "Unsupervised & boundary anomaly models calibrated with SMOTE on the 70% training split.",
        chip=f"Selected: {best_algorithm}",
    )

    both_flagged = int(((df["rule_flag"] == 1) & (df["ml_anomaly"] == 1)).sum())
    ml_only = int(((df["rule_flag"] == 0) & (df["ml_anomaly"] == 1)).sum())
    rule_only = int(((df["rule_flag"] == 1) & (df["ml_anomaly"] == 0)).sum())
    neither = int(((df["rule_flag"] == 0) & (df["ml_anomaly"] == 0)).sum())

    render_mini_stats(
        [
            ("Both Rule + ML Flagged", f"{both_flagged:,}", "Dual-layer confirmed", "#DC2626"),
            ("ML-Only Anomalies", f"{ml_only:,}", "Subtle multi-feature hits", "#D97706"),
            ("Rule-Only Flags", f"{rule_only:,}", "Policy threshold only", ZINC_700),
            ("Normal (Neither)", f"{neither:,}", "Baseline behavior", "#047857"),
        ]
    )

    st.markdown(
        f'<div class="notice-bar">'
        f'<span><strong>Pipeline:</strong> 70% Train ({metadata["train_size"]:,}) / 30% Test ({metadata["test_size"]:,})'
        f' &middot; <strong>Labels:</strong> {html.escape(metadata["label_source"])}'
        f' &middot; <strong>SMOTE:</strong> {html.escape(metadata["smote_note"])}</span>'
        f'<span class="mono-chip">artifacts/best_model.joblib</span></div>',
        unsafe_allow_html=True,
    )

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
        st.dataframe(ml_flagged_df[ml_cols], **STRETCH_KW, hide_index=True, height=400)
    else:
        st.info("No anomalies flagged by the selected ML model.")

# ==================== VIEW 5: CHARTS ====================
elif active_page == "charts":
    render_panel_header(
        "Risk Score & Behavioral Charts",
        "Distribution of 0–100 Intelligent Risk Scores and interactive feature-space scatter analysis.",
        chip="4 Numeric Features",
    )

    fig_hist = px.histogram(
        df,
        x="risk_score",
        nbins=40,
        color="risk_level",
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        color_discrete_map=RISK_COLORS,
        title="Intelligent Risk Score Histogram (0–100)",
        labels={"risk_score": "Risk Score", "count": "Events", "risk_level": "Risk Level"},
    )
    fig_hist = style_plotly(fig_hist, height=370, show_legend=True)
    fig_hist.update_layout(barmode="stack")
    for boundary, label in [(30, "Medium 31"), (60, "High 61"), (80, "Critical 81")]:
        fig_hist.add_vline(
            x=boundary,
            line_dash="dot",
            line_color=ZINC_500,
            line_width=1.2,
            annotation_text=label,
            annotation_position="top",
            annotation_font={"size": 10.5, "color": ZINC_500},
        )
    st.plotly_chart(fig_hist, **STRETCH_KW)

    st.markdown('<div style="border-top:1px solid #E4E4E7; margin:16px 0;"></div>', unsafe_allow_html=True)

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        x_feat = st.selectbox("X-Axis Feature", options=NUMERIC_FEATURES, index=3, key="scatter_x")
    with sc2:
        y_feat = st.selectbox("Y-Axis Feature", options=NUMERIC_FEATURES, index=0, key="scatter_y")
    with sc3:
        color_by = st.selectbox(
            "Color Encoding",
            options=["risk_level", "ml_anomaly", "rule_flag"],
            index=0,
            key="scatter_color",
        )

    scatter_df = df.copy()
    if color_by in ("ml_anomaly", "rule_flag"):
        scatter_df[color_by] = scatter_df[color_by].map({0: "Normal (0)", 1: "Flagged (1)"})
        color_map = {"Normal (0)": ZINC_300, "Flagged (1)": "#DC2626"}
        cat_orders = None
    else:
        color_map = RISK_COLORS
        cat_orders = {"risk_level": RISK_LEVEL_ORDER}

    if len(scatter_df) > 6000:
        high_crit = scatter_df[scatter_df["risk_level"].isin(["High", "Critical"])]
        other = scatter_df[~scatter_df["risk_level"].isin(["High", "Critical"])]
        scatter_plot_df = pd.concat(
            [high_crit, other.sample(n=min(3500, len(other)), random_state=42)]
        )
    else:
        scatter_plot_df = scatter_df

    fig_scatter = px.scatter(
        scatter_plot_df,
        x=x_feat,
        y=y_feat,
        color=color_by,
        size="risk_score",
        size_max=14,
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
        title=f"Behavioral Scatter Plot — {x_feat} vs {y_feat}",
    )
    fig_scatter = style_plotly(fig_scatter, height=430, show_legend=True)
    fig_scatter.update_xaxes(showgrid=True, gridcolor="#F4F4F5")
    st.plotly_chart(fig_scatter, **STRETCH_KW)

# ==================== VIEW 6: EDA ====================
elif active_page == "eda":
    render_panel_header(
        "Exploratory Data Analysis (EDA)",
        "Schema integrity, missingness audit, summary statistics, and SMOTE class balancing.",
        chip="Training-Only SMOTE",
    )

    shape, missing_df, stats_df = compute_eda_summary(df)
    cb = metadata["class_balance"]
    orig_anom_pct = (cb["full_anomaly"] / max(cb["full_normal"] + cb["full_anomaly"], 1)) * 100

    render_mini_stats(
        [
            ("Dataset Shape", f"{shape[0]:,} × {shape[1]}", "Rows × schema columns", ""),
            ("Missing Cells", f"{int(missing_df['Missing Count'].sum()):,}", "Post-cleaning audit", "#047857"),
            ("Original Anomaly Ratio", f"{orig_anom_pct:.2f}%", f"{cb['full_anomaly']:,} anomalous rows", "#D97706"),
            ("Train After SMOTE", f"{cb['train_after_normal']:,} / {cb['train_after_anomaly']:,}", "Normal / Anomaly", ""),
        ]
    )

    eda_left, eda_right = st.columns([1.05, 1.35])
    with eda_left:
        st.markdown("**Missing Values & Column Profile**")
        st.dataframe(missing_df, **STRETCH_KW, hide_index=True, height=340)

    with eda_right:
        st.markdown("**Descriptive Statistics (4 ML Numeric Features)**")
        st.dataframe(stats_df, **STRETCH_KW, hide_index=True, height=200)

        corr = df[NUMERIC_FEATURES].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale=[[0.0, "#F4F4F5"], [0.5, "#FFFFFF"], [1.0, "#18181B"]],
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr = style_plotly(fig_corr, height=270, show_legend=False)
        fig_corr.update_layout(coloraxis_showscale=False)
        fig_corr.update_yaxes(showgrid=False)
        st.plotly_chart(fig_corr, **STRETCH_KW)

    balance_df = pd.DataFrame(
        [
            {"Stage": "Full Dataset", "Class": "Normal (0)", "Count": cb["full_normal"]},
            {"Stage": "Full Dataset", "Class": "Anomaly (1)", "Count": cb["full_anomaly"]},
            {"Stage": "Train (Before SMOTE)", "Class": "Normal (0)", "Count": cb["train_before_normal"]},
            {"Stage": "Train (Before SMOTE)", "Class": "Anomaly (1)", "Count": cb["train_before_anomaly"]},
            {"Stage": "Train (After SMOTE)", "Class": "Normal (0)", "Count": cb["train_after_normal"]},
            {"Stage": "Train (After SMOTE)", "Class": "Anomaly (1)", "Count": cb["train_after_anomaly"]},
            {"Stage": "Test Set (30% Held Out)", "Class": "Normal (0)", "Count": cb["test_normal"]},
            {"Stage": "Test Set (30% Held Out)", "Class": "Anomaly (1)", "Count": cb["test_anomaly"]},
        ]
    )
    fig_bal = px.bar(
        balance_df,
        x="Stage",
        y="Count",
        color="Class",
        barmode="group",
        color_discrete_map={"Normal (0)": ZINC_900, "Anomaly (1)": "#10B981"},
        title="Class Balance Across 70/30 Split & SMOTE Resampling",
        text_auto=True,
    )
    fig_bal = style_plotly(fig_bal, height=340, show_legend=True)
    st.plotly_chart(fig_bal, **STRETCH_KW)

# ==================== VIEW 7: MODEL COMPARISON ====================
elif active_page == "model_comparison":
    render_panel_header(
        "Model Comparison & Selection",
        "Evaluated strictly on the untouched 30% test split. Best model auto-selected by F1 & ROC-AUC.",
        chip=f"Winner: {best_algorithm}",
    )

    st.markdown(
        f'<div class="notice-bar">'
        f'<span><strong>Auto-Selected Model:</strong> {html.escape(best_algorithm)}'
        f' &middot; <strong>F1-Score:</strong> {metadata["best_f1"]:.4f}'
        f' &middot; <strong>ROC-AUC:</strong> {metadata["best_roc_auc"]:.4f}</span>'
        f'<span class="mono-chip">Saved via joblib &rarr; artifacts/</span></div>',
        unsafe_allow_html=True,
    )

    st.dataframe(comparison_df, **STRETCH_KW, hide_index=True)

    mc_left, mc_right = st.columns([1.3, 1.0])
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
            range_y=[0, 1.08],
            color_discrete_sequence=CHART_PALETTE,
            title="3-Algorithm Metric Comparison (Test Set)",
            text_auto=".2f",
        )
        fig_comp = style_plotly(fig_comp, height=400, show_legend=True)
        st.plotly_chart(fig_comp, **STRETCH_KW)

    with mc_right:
        algo_names = comparison_df["Algorithm"].tolist()
        selected_cm_algo = st.selectbox(
            "Confusion Matrix Algorithm",
            options=algo_names,
            index=0,
            key="cm_algo_select",
        )
        cm = ml_report["confusion_matrices"][selected_cm_algo]
        fig_cm = render_confusion_matrix_figure(cm, selected_cm_algo)
        st.plotly_chart(fig_cm, **STRETCH_KW)

# ==================== VIEW 8: INTELLIGENT RISK RANKING ====================
elif active_page == "risk_ranking":
    render_panel_header(
        "Intelligent Risk Ranking",
        "Unified 0–100 threat prioritization combining Layer 1 rules, Layer 2 ML anomalies, and normalized metrics.",
        chip="Low ≤30 · Med 31–60 · High 61–80 · Crit 81–100",
    )

    risk_counts = (
        df["risk_level"]
        .value_counts()
        .reindex(RISK_LEVEL_ORDER, fill_value=0)
        .reset_index()
    )
    risk_counts.columns = ["Risk Level", "Count"]
    cnt_map = dict(zip(risk_counts["Risk Level"], risk_counts["Count"]))

    render_mini_stats(
        [
            ("Low Risk (0–30)", f"{int(cnt_map['Low']):,}", f"{cnt_map['Low'] / max(total_logs, 1) * 100:.1f}% of events", "#047857"),
            ("Medium Risk (31–60)", f"{int(cnt_map['Medium']):,}", f"{cnt_map['Medium'] / max(total_logs, 1) * 100:.1f}% of events", "#B45309"),
            ("High Risk (61–80)", f"{int(cnt_map['High']):,}", f"{cnt_map['High'] / max(total_logs, 1) * 100:.1f}% of events", "#C2410C"),
            ("Critical Risk (81–100)", f"{int(cnt_map['Critical']):,}", f"{cnt_map['Critical'] / max(total_logs, 1) * 100:.1f}% of events", "#DC2626"),
        ]
    )

    dist_col1, dist_col2 = st.columns(2)
    with dist_col1:
        fig_dist = px.bar(
            risk_counts,
            x="Risk Level",
            y="Count",
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
            category_orders={"Risk Level": RISK_LEVEL_ORDER},
            title="Risk Level Distribution",
            text_auto=True,
        )
        fig_dist = style_plotly(fig_dist, height=340, show_legend=False)
        st.plotly_chart(fig_dist, **STRETCH_KW)

    with dist_col2:
        top_10_users = get_top_riskiest_users(user_summary, top_n=10)
        fig_top_users = px.bar(
            top_10_users.sort_values("user_risk_index", ascending=True),
            x="user_risk_index",
            y="user_id",
            orientation="h",
            color_discrete_sequence=[ZINC_900],
            title="Top 10 Riskiest Users (Risk Index)",
            labels={"user_risk_index": "Risk Index", "user_id": ""},
            text_auto=".1f",
        )
        fig_top_users = style_plotly(fig_top_users, height=340, show_legend=False)
        fig_top_users.update_xaxes(showgrid=True, gridcolor="#F4F4F5")
        fig_top_users.update_yaxes(showgrid=False)
        st.plotly_chart(fig_top_users, **STRETCH_KW)

    st.markdown("**Top 10 Riskiest Users**")
    st.dataframe(top_10_users, **STRETCH_KW, hide_index=True, height=320)

    st.markdown("**Top 100 High-Risk Events**")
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
    st.dataframe(top_100_events[top_event_cols], **STRETCH_KW, hide_index=True, height=400)

st.markdown(
    '<div class="app-footer">'
    '<span>An Intelligent System for Insider Threat Detection Using Machine Learning</span>'
    '<span>Streamlit &middot; Scikit-learn &middot; Imbalanced-learn (SMOTE) &middot; Plotly</span>'
    '</div>',
    unsafe_allow_html=True,
)
