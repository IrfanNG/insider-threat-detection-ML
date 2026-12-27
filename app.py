"""An Intelligent System for Insider Threat Detection Using Machine Learning.

Professional SOC-grade Streamlit console built on a Zinc/Neutral shadcn-admin
design system featuring:
- True collapsible icon-rail sidebar (260px expanded <-> 68px icon rail, never hides)
- Paginated shadcn-style data tables with status pills & inline risk meters
- Layer 1: Rule-based insider threat detection
- Layer 2: Machine learning anomaly detection (SMOTE + Isolation Forest, One-Class SVM, K-Means)
- Intelligent Risk Scoring (0–100: Low, Medium, High, Critical)
- 3 Data Inputs: Synthetic Log Generator, CSV Upload, Wazuh JSON Parser
- 8 Dedicated Views + 6 Top-Level KPIs
"""

from __future__ import annotations

import html
import inspect
import math
import os
from typing import Any, Dict, List, Optional, Tuple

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

# Restrained Zinc/Neutral + Semantic Status Palette
ZINC_950 = "#09090B"
ZINC_900 = "#18181B"
ZINC_700 = "#3F3F46"
ZINC_500 = "#71717A"
ZINC_300 = "#D4D4D8"
ZINC_200 = "#E4E4E7"
ZINC_100 = "#F4F4F5"
CANVAS_BG = "#F8F9FA"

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
    "#3B82F6",  # Blue-500
    "#71717A",  # Zinc-500
]

# Crisp 15px inline SVGs for KPI & brand chrome
ICONS = {
    "users": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "logs": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "flag": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg>',
    "cpu": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "alert": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "award": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>',
    "shield": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
}

# Navigation definitions: (page_id, label, material_icon, short_code)
NAV_GROUPS: List[Tuple[str, List[Tuple[str, str, str, str]]]] = [
    (
        "Overview & Logs",
        [
            ("raw_logs", "Raw Logs", ":material/table_rows:", "RL"),
            ("user_summary", "User Activity", ":material/group:", "UA"),
            ("eda", "EDA", ":material/query_stats:", "ED"),
        ],
    ),
    (
        "Detection Layers",
        [
            ("rule_flags", "Rule-Based Flags", ":material/flag:", "RF"),
            ("ml_anomalies", "ML Anomalies", ":material/psychology:", "ML"),
        ],
    ),
    (
        "Analytics & Risk",
        [
            ("charts", "Charts", ":material/bar_chart:", "CH"),
            ("model_comparison", "Model Comparison", ":material/compare_arrows:", "MC"),
            ("risk_ranking", "Risk Ranking", ":material/shield:", "RR"),
        ],
    ),
]

PAGE_META: Dict[str, Tuple[str, str]] = {
    "raw_logs": ("Raw Logs", "Overview & Logs"),
    "user_summary": ("User Activity Summary", "Overview & Logs"),
    "eda": ("Exploratory Data Analysis", "Overview & Logs"),
    "rule_flags": ("Rule-Based Flags", "Detection Layers"),
    "ml_anomalies": ("ML Anomalies", "Detection Layers"),
    "charts": ("Charts", "Analytics & Risk"),
    "model_comparison": ("Model Comparison", "Analytics & Risk"),
    "risk_ranking": ("Intelligent Risk Ranking", "Analytics & Risk"),
}

_BTN_PARAMS = set(inspect.signature(st.button).parameters.keys())
HAS_BUTTON_ICON = "icon" in _BTN_PARAMS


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


def _icon_button(
    label: str,
    *,
    key: str,
    icon: Optional[str] = None,
    fallback_label: str = "",
    help_text: Optional[str] = None,
    btn_type: str = "secondary",
    disabled: bool = False,
    stretch: bool = True,
) -> bool:
    """Version-safe Streamlit button supporting native Material icons."""
    kwargs: Dict[str, Any] = {
        "key": key,
        "type": btn_type,
        "disabled": disabled,
    }
    if help_text:
        kwargs["help"] = help_text
    if stretch:
        kwargs.update(STRETCH_KW)
    if HAS_BUTTON_ICON and icon:
        kwargs["icon"] = icon
        return st.button(label, **kwargs)
    return st.button(label or fallback_label, **kwargs)


def inject_design_system() -> None:
    """Inject constant SOC enterprise CSS with smooth :has()-driven sidebar width & fade animations.

    Keeping the <style> block invariant across reruns prevents React from remounting styles,
    allowing the browser to smoothly animate sidebar width/padding between 262px and 72px.
    """
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {{
            --canvas: {CANVAS_BG};
            --surface: #FFFFFF;
            --fg: {ZINC_950};
            --muted: {ZINC_100};
            --muted-fg: {ZINC_500};
            --border: {ZINC_200};
            --primary: {ZINC_900};
            --primary-fg: #FAFAFA;
            --radius: 9px;
            --shadow-xs: 0 1px 2px rgba(9, 9, 11, 0.04);
            --sb-ease: cubic-bezier(0.22, 1, 0.36, 1);
            --sb-dur: 280ms;
        }}

        @keyframes sbExpandReveal {{
            from {{ opacity: 0; transform: translateX(-6px); }}
            to {{ opacity: 1; transform: translateX(0); }}
        }}
        @keyframes sbRailReveal {{
            from {{ opacity: 0; transform: scale(0.92); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: var(--fg);
            background-color: var(--canvas) !important;
            -webkit-font-smoothing: antialiased;
        }}

        /* Hide noisy default Streamlit header chrome & default hide-completely sidebar toggle */
        #MainMenu, footer, [data-testid="stStatusWidget"], .stDeployButton, [data-testid="stAppDeployButton"],
        [data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"],
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            display: none !important;
        }}

        /* Main content area */
        section[data-testid="stMain"] {{
            transition: margin-left var(--sb-dur) var(--sb-ease), width var(--sb-dur) var(--sb-ease) !important;
        }}
        .block-container {{
            padding-top: 1.35rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1520px;
        }}

        /* Sidebar shell with persistent smooth width/padding transitions */
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF !important;
            border-right: 1px solid var(--border) !important;
            box-shadow: 1px 0 0 rgba(9, 9, 11, 0.02);
            width: 262px !important;
            min-width: 262px !important;
            max-width: 262px !important;
            overflow-x: hidden !important;
            will-change: width, min-width, max-width;
            transition:
                width var(--sb-dur) var(--sb-ease),
                min-width var(--sb-dur) var(--sb-ease),
                max-width var(--sb-dur) var(--sb-ease) !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            width: 100% !important;
            padding-top: 0.9rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            overflow-x: hidden !important;
            transition:
                padding-left var(--sb-dur) var(--sb-ease),
                padding-right var(--sb-dur) var(--sb-ease) !important;
        }}

        /* Expanded state reveal */
        section[data-testid="stSidebar"]:has(.sb-state-expanded) .sidebar-brand-row,
        section[data-testid="stSidebar"]:has(.sb-state-expanded) .sidebar-nav-group,
        section[data-testid="stSidebar"]:has(.sb-state-expanded) .sidebar-status-card,
        section[data-testid="stSidebar"]:has(.sb-state-expanded) [data-testid="stExpander"] {{
            animation: sbExpandReveal 220ms var(--sb-ease) both;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-expanded) button[data-testid^="stBaseButton-"] {{
            animation: sbExpandReveal 200ms var(--sb-ease) both;
        }}

        /* Collapsed 72px icon-rail state (driven purely by marker class -> smooth CSS transition!) */
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) {{
            width: 72px !important;
            min-width: 72px !important;
            max-width: 72px !important;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) > div:first-child {{
            padding-left: 0.55rem !important;
            padding-right: 0.55rem !important;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) button[data-testid^="stBaseButton-"] {{
            padding: 0.42rem 0 !important;
            justify-content: center !important;
            min-height: 36px !important;
            animation: sbRailReveal 220ms var(--sb-ease) both;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) button[data-testid^="stBaseButton-"] > div {{
            justify-content: center !important;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) button[data-testid="stBaseButton-primary"] {{
            background-color: #18181B !important;
            border-color: #18181B !important;
            color: #FAFAFA !important;
        }}
        section[data-testid="stSidebar"]:has(.sb-state-collapsed) button[data-testid="stBaseButton-primary"]:hover {{
            background-color: #27272A !important;
            color: #FAFAFA !important;
        }}
        .sb-state-expanded, .sb-state-collapsed {{
            display: none;
        }}
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.3rem !important;
        }}
        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
            margin: 0 !important;
            padding: 0 !important;
            min-height: 0 !important;
            height: auto !important;
        }}

        .sidebar-brand-row {{
            display: flex;
            align-items: center;
            gap: 9px;
            padding: 2px 0;
        }}
        .sidebar-brand-icon {{
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: var(--primary);
            color: var(--primary-fg);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .sidebar-brand-icon-center {{
            margin: 0 auto 6px auto;
        }}
        .sidebar-brand-title {{
            font-size: 13.5px;
            font-weight: 700;
            color: var(--fg);
            line-height: 1.2;
            letter-spacing: -0.02em;
        }}
        .sidebar-brand-sub {{
            font-size: 11px;
            color: var(--muted-fg);
            line-height: 1.25;
        }}
        .sidebar-divider {{
            border-top: 1px solid var(--border);
            margin: 8px 0 6px 0;
        }}
        .sidebar-nav-group {{
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #A1A1AA;
            margin: 0 !important;
            padding: 9px 0 3px 10px;
            line-height: 1.3;
            display: block;
        }}

        /* Sidebar nav buttons */
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] {{
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            border-radius: 7px !important;
            padding: 0.36rem 0.65rem !important;
            font-size: 13px !important;
            min-height: 35px !important;
            box-shadow: none !important;
            transition: background-color 0.12s ease, color 0.12s ease !important;
        }}
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] > div {{
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            gap: 8px !important;
        }}
        section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] p {{
            text-align: left !important;
            margin: 0 !important;
            font-size: 13px !important;
        }}
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: #52525B !important;
            font-weight: 500 !important;
        }}
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: #F4F4F5 !important;
            color: #09090B !important;
        }}
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
            background-color: #F4F4F5 !important;
            border: 1px solid #E4E4E7 !important;
            color: #09090B !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {{
            background-color: #E4E4E7 !important;
            color: #09090B !important;
        }}

        /* Data Source Expander inside sidebar */
        section[data-testid="stSidebar"] [data-testid="stExpander"] {{
            background: #FAFAFA !important;
            border: 1px solid var(--border) !important;
            border-radius: var(--radius) !important;
            margin-top: 10px !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid^="stBaseButton-"] > div {{
            justify-content: center !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid^="stBaseButton-"] p {{
            text-align: center !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-primary"] {{
            justify-content: center !important;
            background-color: #18181B !important;
            border: 1px solid #18181B !important;
            color: #FAFAFA !important;
            font-weight: 500 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-primary"]:hover {{
            background-color: #27272A !important;
            color: #FAFAFA !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stExpander"] button[data-testid="stBaseButton-secondary"] {{
            justify-content: center !important;
            background-color: #FFFFFF !important;
            border: 1px solid #E4E4E7 !important;
            color: #18181B !important;
        }}

        .sidebar-status-card {{
            background: #FAFAFA;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 10px 12px;
            margin-top: 10px;
        }}
        .sidebar-status-row {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
            font-size: 11px;
            padding: 4px 0;
            border-bottom: 1px solid #ECECEF;
        }}
        .sidebar-status-row:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .sidebar-status-k {{ color: var(--muted-fg); flex-shrink: 0; }}
        .sidebar-status-v {{
            color: var(--fg);
            font-family: 'JetBrains Mono', monospace;
            font-size: 10.5px;
            font-weight: 500;
            text-align: right;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        /* Top console header bar */
        .console-header {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            padding: 14px 18px;
            margin-bottom: 16px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }}
        .breadcrumb {{
            font-size: 11px;
            font-weight: 500;
            color: var(--muted-fg);
            margin-bottom: 3px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .breadcrumb-cur {{
            color: var(--fg);
            font-weight: 600;
        }}
        div.console-header h1.console-title {{
            font-size: 19px !important;
            font-weight: 700 !important;
            color: var(--fg) !important;
            letter-spacing: -0.025em !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.25 !important;
        }}
        .console-sub {{
            font-size: 12.5px;
            color: var(--muted-fg);
            margin: 2px 0 0 0;
        }}
        .header-chips {{
            display: flex;
            align-items: center;
            gap: 7px;
            flex-wrap: wrap;
        }}
        .mono-chip {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid var(--border);
            background: #FAFAFA;
            color: #3F3F46;
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 500;
            line-height: 1.2;
        }}
        .mono-chip-dark {{
            background: var(--primary);
            border-color: var(--primary);
            color: var(--primary-fg);
        }}
        .dot-live {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }}

        /* 6-Card KPI Grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        @media (max-width: 1180px) {{
            .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            padding: 13px 15px;
            position: relative;
            overflow: hidden;
        }}
        .kpi-accent-warn {{ border-top: 2px solid #D97706; }}
        .kpi-accent-danger {{ border-top: 2px solid #DC2626; }}
        .kpi-accent-dark {{ border-top: 2px solid #18181B; }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 7px;
        }}
        .kpi-label {{
            font-size: 11.5px;
            font-weight: 500;
            color: var(--muted-fg);
        }}
        .kpi-icon-box {{
            width: 26px;
            height: 26px;
            border-radius: 6px;
            background: #F4F4F5;
            color: #52525B;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .kpi-value {{
            font-size: 22px;
            font-weight: 700;
            color: var(--fg);
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .kpi-value-algo {{ font-size: 17px; letter-spacing: -0.02em; }}
        .kpi-value-danger {{ color: #DC2626; }}
        .kpi-value-warn {{ color: #D97706; }}
        .kpi-sub {{
            margin-top: 5px;
            font-size: 11px;
            color: var(--muted-fg);
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}

        /* Surface cards & headers */
        .panel-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin: 4px 0 12px 0;
        }}
        .panel-title {{
            font-size: 15px;
            font-weight: 600;
            color: var(--fg);
            letter-spacing: -0.015em;
            margin: 0;
        }}
        .panel-desc {{
            font-size: 12.5px;
            color: var(--muted-fg);
            margin: 2px 0 0 0;
        }}

        .mini-grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 14px;
        }}
        .mini-card {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            padding: 12px 14px;
        }}
        .mini-label {{ font-size: 11.5px; font-weight: 500; color: var(--muted-fg); margin-bottom: 4px; }}
        .mini-val {{ font-size: 20px; font-weight: 700; color: var(--fg); font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}
        .mini-sub {{ font-size: 11px; color: var(--muted-fg); font-family: 'JetBrains Mono', monospace; margin-top: 3px; }}

        .kv-card {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            overflow: hidden;
            margin-bottom: 14px;
        }}
        .kv-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 10px 14px;
            border-bottom: 1px solid #F4F4F5;
            font-size: 12.5px;
        }}
        .kv-row:last-child {{ border-bottom: none; }}
        .kv-key {{ color: #3F3F46; font-weight: 500; }}
        .kv-val {{
            color: var(--fg);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            font-size: 12px;
        }}

        .notice-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 10px 14px;
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            font-size: 12.5px;
            color: #3F3F46;
            margin-bottom: 14px;
        }}
        .notice-bar strong {{ color: var(--fg); }}

        /* Bespoke shadcn DataTable */
        .dt-wrap {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            overflow-x: auto;
            margin-bottom: 10px;
        }}
        table.dt {{
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            text-align: left;
        }}
        table.dt thead th {{
            background: #FAFAFA;
            color: #71717A;
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 9px 9px;
            border-bottom: 1px solid var(--border);
            white-space: nowrap;
        }}
        table.dt tbody td {{
            padding: 8px 9px;
            border-bottom: 1px solid #F4F4F5;
            color: #18181B;
            vertical-align: middle;
            white-space: nowrap;
        }}
        table.dt tbody td.dt-wrap-cell {{
            white-space: normal;
            max-width: 280px;
            font-size: 11.5px;
            color: #52525B;
        }}
        table.dt tbody tr:last-child td {{ border-bottom: none; }}
        table.dt tbody tr:hover td {{ background: #FAFAFA; }}
        .dt-mono {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-variant-numeric: tabular-nums;
        }}
        .dt-num {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            font-variant-numeric: tabular-nums;
            text-align: right;
        }}
        .dt-muted {{ color: #71717A; }}
        .dt-bold {{ font-weight: 600; color: #09090B; }}

        /* Status pill badges */
        .pill {{
            display: inline-flex;
            align-items: center;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            border: 1px solid transparent;
            line-height: 1.3;
        }}
        .pill-low {{ background: #ECFDF5; color: #047857; border-color: #A7F3D0; }}
        .pill-medium {{ background: #FFFBEB; color: #B45309; border-color: #FDE68A; }}
        .pill-high {{ background: #FFF7ED; color: #C2410C; border-color: #FED7AA; }}
        .pill-critical {{ background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }}
        .pill-dark {{ background: #18181B; color: #FAFAFA; border-color: #18181B; }}
        .pill-neutral {{ background: #F4F4F5; color: #52525B; border-color: #E4E4E7; }}

        /* Inline Risk Score Bar */
        .risk-meter {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }}
        .risk-bar-bg {{
            width: 40px;
            height: 5px;
            background: #F4F4F5;
            border-radius: 999px;
            overflow: hidden;
            display: inline-block;
        }}
        .risk-bar-fill {{
            height: 100%;
            border-radius: 999px;
            display: block;
        }}

        /* Pagination info bar */
        .pg-meta {{
            font-size: 12px;
            color: var(--muted-fg);
            font-family: 'JetBrains Mono', monospace;
            padding-top: 8px;
        }}
        .pg-page-indicator {{
            font-size: 12px;
            font-weight: 600;
            color: var(--fg);
            font-family: 'JetBrains Mono', monospace;
            text-align: center;
            padding-top: 8px;
        }}

        /* Main-area action & pagination buttons */
        section[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
        section[data-testid="stMain"] .stDownloadButton > button {{
            background-color: #FFFFFF !important;
            color: #18181B !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 6px !important;
            font-size: 12px !important;
            font-weight: 500 !important;
            box-shadow: var(--shadow-xs) !important;
        }}
        section[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover,
        section[data-testid="stMain"] .stDownloadButton > button:hover {{
            background-color: #F4F4F5 !important;
            border-color: #D4D4D8 !important;
        }}
        section[data-testid="stMain"] button[data-testid="stBaseButton-primary"] {{
            background-color: #18181B !important;
            color: #FAFAFA !important;
            border: 1px solid #18181B !important;
            border-radius: 6px !important;
            font-size: 12px !important;
            font-weight: 500 !important;
        }}

        /* Card frame around Plotly charts */
        div[data-testid="stPlotlyChart"] {{
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: var(--radius);
            box-shadow: var(--shadow-xs);
            padding: 8px 10px 4px 10px;
            margin-bottom: 12px;
        }}

        /* Subtle footer */
        .app-footer {{
            margin-top: 26px;
            padding-top: 12px;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            font-size: 11.5px;
            color: var(--muted-fg);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360, show_legend: bool = True) -> go.Figure:
    """Apply consistent Zinc/Neutral shadcn-admin styling to Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        font={"family": "Inter, -apple-system, sans-serif", "size": 12, "color": ZINC_700},
        title={"font": {"size": 13.5, "color": ZINC_950}, "x": 0.0, "xanchor": "left", "y": 0.97},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin={"l": 12, "r": 12, "t": 58 if show_legend else 42, "b": 22},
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


def _fmt_cell(col: str, val: Any) -> Tuple[str, str]:
    """Format a DataTable cell value with semantic badges, meters, and clean alignment.

    Returns (html_content, td_css_class).
    """
    if pd.isna(val):
        return '<span class="dt-muted">—</span>', ""

    if col == "risk_level":
        s = str(val)
        cls_map = {
            "Low": "pill-low",
            "Medium": "pill-medium",
            "High": "pill-high",
            "Critical": "pill-critical",
        }
        return f'<span class="pill {cls_map.get(s, "pill-neutral")}">{html.escape(s)}</span>', ""

    if col in ("risk_score", "max_risk_score", "avg_risk_score", "user_risk_index"):
        num = float(val)
        color = (
            RISK_COLORS["Low"]
            if num <= 30
            else RISK_COLORS["Medium"]
            if num <= 60
            else RISK_COLORS["High"]
            if num <= 80
            else RISK_COLORS["Critical"]
        )
        pct = max(0.0, min(100.0, num))
        return (
            f'<span class="risk-meter">'
            f'<span class="risk-bar-bg"><span class="risk-bar-fill" style="width:{pct:.0f}%;background:{color};"></span></span>'
            f'<span class="dt-mono dt-bold">{num:.1f}</span>'
            f"</span>"
        ), ""

    if col == "login_status":
        s = str(val).lower()
        pill = "pill-critical" if s == "failed" else "pill-low"
        return f'<span class="pill {pill}">{html.escape(s)}</span>', ""

    if col in ("rule_flag", "ml_anomaly"):
        flagged = int(val) == 1
        if flagged:
            lbl = "Rule Hit" if col == "rule_flag" else "Anomaly"
            pill = "pill-high" if col == "rule_flag" else "pill-critical"
            return f'<span class="pill {pill}">{lbl}</span>', ""
        return '<span class="pill pill-neutral">Normal</span>', ""

    if col == "Selected":
        s = str(val)
        if s == "Best":
            return '<span class="pill pill-dark">Best</span>', ""
        return '<span class="dt-muted">—</span>', ""

    if col == "timestamp":
        if isinstance(val, pd.Timestamp):
            return html.escape(val.strftime("%Y-%m-%d %H:%M")), "dt-mono dt-muted"
        return html.escape(str(val)[:16]), "dt-mono dt-muted"

    if col == "user_id":
        return html.escape(str(val)), "dt-mono dt-bold"

    if col in ("source_ip", "log_source", "event_type"):
        return html.escape(str(val)), "dt-mono"

    if col in ("rule_reasons", "destination"):
        return html.escape(str(val)), "dt-wrap-cell"

    if col in ("data_transfer_mb", "total_data_transfer_mb"):
        return f"{float(val):,.1f} MB", "dt-num"

    if col in ("session_duration_minutes", "avg_session_duration"):
        return f"{float(val):,.1f}m", "dt-num"

    if col in ("ml_anomaly_score", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Selection Score"):
        return f"{float(val):.4f}", "dt-num"

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if isinstance(val, int) or float(val).is_integer():
            return f"{int(val):,}", "dt-num"
        return f"{float(val):,.2f}", "dt-num"

    return html.escape(str(val)), ""


COLUMN_LABELS: Dict[str, str] = {
    "timestamp": "Timestamp",
    "user_id": "User",
    "event_type": "Event",
    "login_status": "Status",
    "file_access_count": "Files",
    "failed_login_count": "Failed",
    "session_duration_minutes": "Session",
    "data_transfer_mb": "Transfer",
    "source_ip": "Source IP",
    "destination": "Destination",
    "log_source": "Source",
    "risk_score": "Risk Score",
    "risk_level": "Risk",
    "rule_flag": "Layer 1",
    "ml_anomaly": "Layer 2",
    "ml_anomaly_score": "ML Score",
    "rule_reasons": "Triggered Rules",
    "total_events": "Events",
    "total_login_count": "Logins",
    "avg_session_duration": "Avg Session",
    "total_file_access": "Total Files",
    "total_data_transfer_mb": "Total Transfer",
    "rule_flags": "Rule Hits",
    "ml_anomalies": "ML Hits",
    "avg_risk_score": "Avg Risk",
    "max_risk_score": "Peak Risk",
    "critical_events": "Critical",
    "late_night_events": "Late Night",
    "user_risk_index": "Risk Index",
}


def render_paginated_table(
    df: pd.DataFrame,
    columns: List[str],
    key: str,
    default_page_size: int = 15,
    page_sizes: Tuple[int, ...] = (10, 15, 25, 50, 100),
    empty_message: str = "No matching records found.",
) -> None:
    """Render a professional shadcn-style DataTable with complete pagination controls."""
    total_rows = len(df)
    if total_rows == 0:
        st.info(empty_message)
        return

    page_key = f"pg_num_{key}"
    size_key = f"pg_size_{key}"

    if size_key not in st.session_state:
        st.session_state[size_key] = default_page_size
    page_size = int(st.session_state[size_key])

    total_pages = max(1, math.ceil(total_rows / page_size))
    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    current_page = max(1, min(int(st.session_state[page_key]), total_pages))
    st.session_state[page_key] = current_page

    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    page_df = df.iloc[start_idx:end_idx]

    # Build compact single-line HTML table (zero indentation -> safe from Markdown code blocks)
    valid_cols = [c for c in columns if c in page_df.columns]
    th_html = "".join(
        f"<th>{html.escape(COLUMN_LABELS.get(c, c))}</th>"
        for c in valid_cols
    )

    body_rows: List[str] = []
    for _, row in page_df.iterrows():
        tds = []
        for c in valid_cols:
            cell_html, td_cls = _fmt_cell(c, row[c])
            cls_attr = f' class="{td_cls}"' if td_cls else ""
            tds.append(f"<td{cls_attr}>{cell_html}</td>")
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    table_html = (
        f'<div class="dt-wrap"><table class="dt">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    # Pagination toolbar directly below table
    p_info, p_size, p_first, p_prev, p_ind, p_next, p_last = st.columns(
        [2.6, 1.15, 0.55, 0.72, 1.05, 0.72, 0.55]
    )
    with p_info:
        st.markdown(
            f'<div class="pg-meta">Showing {start_idx + 1:,}–{end_idx:,} of {total_rows:,} rows</div>',
            unsafe_allow_html=True,
        )
    with p_size:
        chosen_size = st.selectbox(
            "Rows per page",
            options=list(page_sizes),
            index=list(page_sizes).index(page_size) if page_size in page_sizes else 1,
            key=f"sel_size_{key}",
            label_visibility="collapsed",
            format_func=lambda n: f"{n} / page",
        )
        if chosen_size != page_size:
            st.session_state[size_key] = chosen_size
            st.session_state[page_key] = 1
            st.rerun()
    with p_first:
        if st.button("«", key=f"pg_first_{key}", disabled=current_page <= 1, help="First page", **STRETCH_KW):
            st.session_state[page_key] = 1
            st.rerun()
    with p_prev:
        if st.button("Prev", key=f"pg_prev_{key}", disabled=current_page <= 1, **STRETCH_KW):
            st.session_state[page_key] = current_page - 1
            st.rerun()
    with p_ind:
        st.markdown(
            f'<div class="pg-page-indicator">{current_page} / {total_pages}</div>',
            unsafe_allow_html=True,
        )
    with p_next:
        if st.button("Next", key=f"pg_next_{key}", disabled=current_page >= total_pages, **STRETCH_KW):
            st.session_state[page_key] = current_page + 1
            st.rerun()
    with p_last:
        if st.button("»", key=f"pg_last_{key}", disabled=current_page >= total_pages, help="Last page", **STRETCH_KW):
            st.session_state[page_key] = total_pages
            st.rerun()


def render_kpi_grid(cards: List[Dict[str, str]]) -> None:
    """Render the 6 top-level KPI cards."""
    items_html = []
    for c in cards:
        val_cls = "kpi-value"
        card_cls = "kpi-card"
        if c.get("tone") == "danger":
            val_cls += " kpi-value-danger"
            card_cls += " kpi-accent-danger"
        elif c.get("tone") == "warn":
            val_cls += " kpi-value-warn"
            card_cls += " kpi-accent-warn"
        elif c.get("tone") == "algo":
            val_cls += " kpi-value-algo"
            card_cls += " kpi-accent-dark"

        items_html.append(
            f'<div class="{card_cls}">'
            f'<div class="kpi-top">'
            f'<span class="kpi-label">{html.escape(c["label"])}</span>'
            f'<span class="kpi-icon-box">{ICONS[c["icon"]]}</span>'
            f"</div>"
            f'<div class="{val_cls}" title="{html.escape(c["value"])}">{html.escape(c["value"])}</div>'
            f'<div class="kpi-sub">{html.escape(c["sub"])}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_mini_stats(items: List[Tuple[str, str, str, str]]) -> None:
    """Render a 4-column mini stat strip."""
    cards_html = []
    for label, value, sub, color in items:
        style_attr = f' style="color:{color};"' if color else ""
        cards_html.append(
            f'<div class="mini-card">'
            f'<div class="mini-label">{html.escape(label)}</div>'
            f'<div class="mini-val"{style_attr}>{html.escape(value)}</div>'
            f'<div class="mini-sub">{html.escape(sub)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="mini-grid-4">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_panel_header(title: str, desc: str = "", chip: str = "") -> None:
    """Render a clean section header with optional right-aligned monospace chip."""
    chip_html = f'<span class="mono-chip">{html.escape(chip)}</span>' if chip else ""
    desc_html = f'<p class="panel-desc">{html.escape(desc)}</p>' if desc else ""
    st.markdown(
        f'<div class="panel-header"><div><h3 class="panel-title">{html.escape(title)}</h3>{desc_html}</div>{chip_html}</div>',
        unsafe_allow_html=True,
    )


def render_confusion_matrix_figure(cm: list, algo_name: str) -> go.Figure:
    """Create a neutral-slate Plotly heatmap for a 2x2 confusion matrix."""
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
    fig = style_plotly(fig, height=345, show_legend=False)
    fig.update_layout(
        title={"text": f"Confusion Matrix — {algo_name}"},
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis={"autorange": "reversed", "showgrid": False},
        xaxis={"showgrid": False},
    )
    return fig


def execute_full_pipeline(raw_df: pd.DataFrame, source_label: str) -> None:
    """Run cleaning -> Layer 1 rules -> Layer 2 ML -> Risk Scoring and reset pagination."""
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

    # Reset pagination pages when a new dataset is loaded
    for k in list(st.session_state.keys()):
        if k.startswith("pg_num_"):
            st.session_state[k] = 1


# --- Session State Defaults ---
if "sidebar_collapsed" not in st.session_state:
    st.session_state["sidebar_collapsed"] = False
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "raw_logs"
if "open_data_expander" not in st.session_state:
    st.session_state["open_data_expander"] = False

sidebar_collapsed: bool = bool(st.session_state["sidebar_collapsed"])

# Inject constant CSS (sidebar width/padding smoothly transitions via :has() marker)
inject_design_system()

# Auto-load default 5,000 synthetic logs on initial launch (unless manually cleared)
if not st.session_state.get("data_loaded") and not st.session_state.get("manually_cleared", False):
    with st.spinner("Initializing default 5,000 synthetic logs & training ML models..."):
        default_df = generate_synthetic_logs(num_logs=5000, num_users=200, anomaly_ratio=0.09, seed=42)
        execute_full_pipeline(
            default_df,
            source_label="Synthetic (5,000 rows · 200 users)",
        )

uploader_key = st.session_state.get("uploader_key", 0)
data_is_loaded = bool(st.session_state.get("data_loaded"))

# ==================== SIDEBAR (EXPANDED <-> 72px ICON RAIL) ====================
with st.sidebar:
    if sidebar_collapsed:
        # Hidden marker triggers smooth CSS :has(.sb-state-collapsed) width glide
        st.markdown(
            f'<div class="sb-state-collapsed"></div>'
            f'<div class="sidebar-brand-icon sidebar-brand-icon-center">{ICONS["shield"]}</div>',
            unsafe_allow_html=True,
        )
        if _icon_button(
            "",
            key="sb_expand_btn",
            icon=":material/left_panel_open:",
            fallback_label="»",
            help_text="Expand sidebar",
            btn_type="secondary",
        ):
            st.session_state["sidebar_collapsed"] = False
            st.rerun()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        for _, items in NAV_GROUPS:
            for page_id, page_label, mat_icon, short_code in items:
                is_active = st.session_state["active_page"] == page_id
                if _icon_button(
                    "",
                    key=f"rail_nav_{page_id}",
                    icon=mat_icon,
                    fallback_label=short_code,
                    help_text=page_label,
                    btn_type="primary" if is_active else "secondary",
                ):
                    st.session_state["active_page"] = page_id
                    st.rerun()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        if _icon_button(
            "",
            key="rail_data_btn",
            icon=":material/database:",
            fallback_label="DS",
            help_text="Open Data Source & Generator",
            btn_type="secondary",
        ):
            st.session_state["sidebar_collapsed"] = False
            st.session_state["open_data_expander"] = True
            st.rerun()

    else:
        # Hidden marker triggers smooth CSS :has(.sb-state-expanded) width glide
        st.markdown('<div class="sb-state-expanded"></div>', unsafe_allow_html=True)
        # Full 262px Professional Dashboard Sidebar
        b_col, t_col = st.columns([4.2, 1.1])
        with b_col:
            st.markdown(
                f'<div class="sidebar-brand-row">'
                f'<div class="sidebar-brand-icon">{ICONS["shield"]}</div>'
                f'<div><div class="sidebar-brand-title">Insider Threat ML</div>'
                f'<div class="sidebar-brand-sub">Security Console</div></div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with t_col:
            if _icon_button(
                "",
                key="sb_collapse_btn",
                icon=":material/left_panel_close:",
                fallback_label="«",
                help_text="Collapse to icon bar",
                btn_type="secondary",
            ):
                st.session_state["sidebar_collapsed"] = True
                st.rerun()

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        for group_label, items in NAV_GROUPS:
            st.markdown(f'<div class="sidebar-nav-group">{html.escape(group_label)}</div>', unsafe_allow_html=True)
            for page_id, page_label, mat_icon, _ in items:
                is_active = st.session_state["active_page"] == page_id
                if _icon_button(
                    page_label,
                    key=f"nav_{page_id}",
                    icon=mat_icon,
                    btn_type="primary" if is_active else "secondary",
                ):
                    st.session_state["active_page"] = page_id
                    st.rerun()

        exp_default = (not data_is_loaded) or bool(st.session_state.get("open_data_expander", False))
        st.session_state["open_data_expander"] = False

        with st.expander("Data Source & Generator", expanded=exp_default):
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
                f'<div class="sidebar-nav-group" style="padding:0 0 4px 0;">Active Run</div>'
                f'<div class="sidebar-status-row"><span class="sidebar-status-k">Dataset</span><span class="sidebar-status-v" title="{html.escape(st.session_state["source_label"])}">{html.escape(st.session_state["source_label"])}</span></div>'
                f'<div class="sidebar-status-row"><span class="sidebar-status-k">Split</span><span class="sidebar-status-v">70% / 30%</span></div>'
                f'<div class="sidebar-status-row"><span class="sidebar-status-k">SMOTE</span><span class="sidebar-status-v">{smote_txt}</span></div>'
                f'<div class="sidebar-status-row"><span class="sidebar-status-k">Artifacts</span><span class="sidebar-status-v">artifacts/*.joblib</span></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

if not st.session_state.get("data_loaded"):
    st.markdown(
        '<div class="console-header">'
        '<div><div class="breadcrumb">Security Console <span>/</span> <span class="breadcrumb-cur">No Dataset</span></div>'
        '<h1 class="console-title">An Intelligent System for Insider Threat Detection Using Machine Learning</h1>'
        '<p class="console-sub">Open Data Source &amp; Generator in the sidebar to generate synthetic logs, upload CSV, or load Wazuh JSON.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

st.session_state["manually_cleared"] = False

df: pd.DataFrame = st.session_state["df"]
user_summary: pd.DataFrame = st.session_state["user_summary"]
ml_report: Dict[str, Any] = st.session_state["ml_report"]
metadata: Dict[str, Any] = ml_report["metadata"]
comparison_df: pd.DataFrame = ml_report["comparison_df"]

active_page = st.session_state.get("active_page", "raw_logs")
page_title, page_group = PAGE_META.get(active_page, ("Raw Logs", "Overview & Logs"))

# --- Compute Top-Level KPIs ---
total_users = int(df["user_id"].nunique())
total_logs = int(len(df))
rule_flags_count = int(df["rule_flag"].sum())
ml_anomalies_count = int(df["ml_anomaly"].sum())
critical_risk_count = int((df["risk_level"] == "Critical").sum())
best_algorithm = str(ml_report["best_algorithm"])

# --- Console Header Bar ---
st.markdown(
    f'<div class="console-header">'
    f'<div>'
    f'<div class="breadcrumb">Insider Threat Detection <span>/</span> {html.escape(page_group)} <span>/</span> <span class="breadcrumb-cur">{html.escape(page_title)}</span></div>'
    f'<h1 class="console-title">An Intelligent System for Insider Threat Detection Using Machine Learning</h1>'
    f'<p class="console-sub">Dual-layer SIEM engine — Rule-Based Layer 1, SMOTE-balanced ML Layer 2, and 0–100 Intelligent Risk Scoring.</p>'
    f"</div>"
    f'<div class="header-chips">'
    f'<span class="mono-chip"><span class="dot-live"></span> {html.escape(st.session_state["source_label"])}</span>'
    f'<span class="mono-chip mono-chip-dark">Best: {html.escape(best_algorithm)}</span>'
    f"</div>"
    f"</div>",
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

# ==================== VIEW 1: RAW LOGS ====================
if active_page == "raw_logs":
    render_panel_header(
        "Raw Security Logs",
        "Standardized 11-column log stream enriched with Intelligent Risk Score and severity tier.",
        chip=f"{total_logs:,} entries",
    )

    fcol1, fcol2, fcol3, fcol4 = st.columns([1.2, 1.0, 1.5, 0.8])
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

    with fcol4:
        st.markdown('<div style="height:26px;"></div>', unsafe_allow_html=True)
        csv_export = filtered_raw[EXPECTED_COLUMNS].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export CSV",
            data=csv_export,
            file_name="insider_threat_logs.csv",
            mime="text/csv",
            **STRETCH_KW,
        )

    raw_display_cols = [
        "timestamp",
        "user_id",
        "event_type",
        "login_status",
        "file_access_count",
        "failed_login_count",
        "session_duration_minutes",
        "data_transfer_mb",
        "source_ip",
        "destination",
        "risk_score",
        "risk_level",
    ]
    render_paginated_table(filtered_raw, raw_display_cols, key="raw_logs", default_page_size=15)

# ==================== VIEW 2: USER ACTIVITY SUMMARY ====================
elif active_page == "user_summary":
    render_panel_header(
        "User Activity Summary",
        "Per-user behavioral profile sorted by peak risk score, average score, and critical incidents.",
        chip=f"{len(user_summary):,} users",
    )

    u_col1, u_col2 = st.columns([1.4, 1.0])
    with u_col1:
        search_user = st.text_input("Search User ID", placeholder="e.g. USR012", key="summary_user_search")
    with u_col2:
        only_flagged = st.selectbox(
            "Account Filter",
            options=["All Users", "Users with Critical Alerts", "Users with Rule or ML Flags"],
            key="summary_account_filter",
        )

    summary_view = user_summary.copy()
    if search_user.strip():
        summary_view = summary_view[
            summary_view["user_id"].str.contains(search_user.strip(), case=False, na=False)
        ]
    if only_flagged == "Users with Critical Alerts":
        summary_view = summary_view[summary_view["critical_events"] > 0]
    elif only_flagged == "Users with Rule or ML Flags":
        summary_view = summary_view[(summary_view["rule_flags"] > 0) | (summary_view["ml_anomalies"] > 0)]

    summary_cols = [
        "user_id",
        "total_events",
        "total_login_count",
        "failed_login_count",
        "avg_session_duration",
        "total_file_access",
        "total_data_transfer_mb",
        "rule_flags",
        "ml_anomalies",
        "critical_events",
        "avg_risk_score",
        "max_risk_score",
    ]
    render_paginated_table(summary_view, summary_cols, key="user_summary", default_page_size=15)

# ==================== VIEW 3: RULE-BASED FLAGS ====================
elif active_page == "rule_flags":
    render_panel_header(
        "Layer 1: Rule-Based Detection",
        "Deterministic security policy thresholds evaluated per event prior to ML anomaly scoring.",
        chip=f"{rule_flags_count:,} flagged",
    )

    rule_breakdown_df = get_rule_breakdown(df)
    rb_left, rb_right = st.columns([1.15, 1.85])
    with rb_left:
        rule_rows_html = "".join(
            f'<div class="kv-row">'
            f'<span class="kv-key">{html.escape(str(r["Rule"]))}</span>'
            f'<span class="kv-val">{int(r["Flagged Events"]):,}</span>'
            f"</div>"
            for _, r in rule_breakdown_df.iterrows()
        )
        st.markdown(
            f'<div class="kv-card">'
            f'<div class="kv-row" style="background:#FAFAFA;">'
            f'<span class="kv-key" style="color:#09090B;font-weight:600;">Active Policy Rule</span>'
            f'<span class="kv-val" style="color:#71717A;">Hits</span>'
            f"</div>"
            f"{rule_rows_html}"
            f"</div>",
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
        fig_rules = style_plotly(fig_rules, height=250, show_legend=False)
        fig_rules.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
        fig_rules.update_xaxes(showgrid=True, gridcolor="#F4F4F5")
        fig_rules.update_yaxes(showgrid=False)
        st.plotly_chart(fig_rules, **STRETCH_KW)

    flagged_rules_df = df[df["rule_flag"] == 1].sort_values("risk_score", ascending=False)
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
    render_paginated_table(
        flagged_rules_df,
        rule_cols,
        key="rule_flags",
        default_page_size=15,
        empty_message="No logs triggered Layer 1 rule thresholds.",
    )

# ==================== VIEW 4: ML ANOMALIES ====================
elif active_page == "ml_anomalies":
    render_panel_header(
        "Layer 2: Machine Learning Anomaly Detection",
        "Unsupervised & boundary anomaly models calibrated with SMOTE strictly on the 70% training split.",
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
    render_paginated_table(
        ml_flagged_df,
        ml_cols,
        key="ml_anomalies",
        default_page_size=15,
        empty_message="No anomalies flagged by the selected ML model.",
    )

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
    fig_hist = style_plotly(fig_hist, height=360, show_legend=True)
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
    fig_scatter = style_plotly(fig_scatter, height=420, show_legend=True)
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
        render_paginated_table(
            missing_df,
            list(missing_df.columns),
            key="eda_missing",
            default_page_size=10,
            page_sizes=(5, 10, 15),
        )

    with eda_right:
        st.markdown("**Descriptive Statistics (4 ML Numeric Features)**")
        render_paginated_table(
            stats_df,
            list(stats_df.columns),
            key="eda_stats",
            default_page_size=10,
            page_sizes=(4, 10),
        )

        corr = df[NUMERIC_FEATURES].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale=[[0.0, "#F4F4F5"], [0.5, "#FFFFFF"], [1.0, "#18181B"]],
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr = style_plotly(fig_corr, height=265, show_legend=False)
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

    render_paginated_table(
        comparison_df,
        list(comparison_df.columns),
        key="model_comparison",
        default_page_size=10,
        page_sizes=(5, 10),
    )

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
    top_user_cols = [
        "user_id",
        "user_risk_index",
        "max_risk_score",
        "avg_risk_score",
        "critical_events",
        "rule_flags",
        "ml_anomalies",
        "total_data_transfer_mb",
        "total_file_access",
        "failed_login_count",
    ]
    render_paginated_table(
        top_10_users,
        top_user_cols,
        key="top_10_users",
        default_page_size=10,
        page_sizes=(5, 10),
    )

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
        "data_transfer_mb",
        "file_access_count",
        "failed_login_count",
        "session_duration_minutes",
        "rule_reasons",
    ]
    render_paginated_table(
        top_100_events,
        top_event_cols,
        key="top_100_events",
        default_page_size=15,
        page_sizes=(10, 15, 25, 50, 100),
    )

st.markdown(
    '<div class="app-footer">'
    "<span>An Intelligent System for Insider Threat Detection Using Machine Learning</span>"
    "<span>Streamlit &middot; Scikit-learn &middot; Imbalanced-learn (SMOTE) &middot; Plotly</span>"
    "</div>",
    unsafe_allow_html=True,
)
