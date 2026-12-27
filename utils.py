"""Core utilities for the Insider Threat Detection System.

Includes:
- Schema validation & CSV cleaning
- Synthetic log generator (1,000–10,000 logs, 200 users, ~9% anomalies)
- Layer 1 rule-based detection
- Per-user activity summarization
- Intelligent Risk Scoring (0–100) and risk-level categorization
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import IO, Tuple, Union

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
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
    "log_source",
]

NUMERIC_FEATURES = [
    "file_access_count",
    "failed_login_count",
    "session_duration_minutes",
    "data_transfer_mb",
]

RISK_LEVEL_ORDER = ["Low", "Medium", "High", "Critical"]

# Layer 1 Rule-Based thresholds
RULE_FAILED_LOGIN_THRESHOLD = 4
RULE_DATA_TRANSFER_THRESHOLD = 150.0
RULE_FILE_ACCESS_THRESHOLD = 60
RULE_SESSION_DURATION_THRESHOLD = 300.0
RULE_SESSION_DATA_THRESHOLD = 80.0


def load_csv_logs(source: Union[str, IO]) -> pd.DataFrame:
    """Load CSV log data from a file path or uploaded file-like object."""
    df = pd.read_csv(source)
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}")
    return df


def clean_logs(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean raw log DataFrame into standard types."""
    clean = df.copy()

    # Preserve optional ground-truth label if present
    has_ground_truth = "is_anomaly" in clean.columns

    clean["timestamp"] = pd.to_datetime(clean["timestamp"], errors="coerce")
    clean = clean.dropna(subset=["timestamp"])

    for col in ["user_id", "event_type", "login_status", "source_ip", "destination", "log_source"]:
        clean[col] = clean[col].fillna("unknown").astype(str).str.strip()

    clean["file_access_count"] = (
        pd.to_numeric(clean["file_access_count"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    )
    clean["failed_login_count"] = (
        pd.to_numeric(clean["failed_login_count"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
    )
    clean["session_duration_minutes"] = (
        pd.to_numeric(clean["session_duration_minutes"], errors="coerce").fillna(0).clip(lower=0).round(1)
    )
    clean["data_transfer_mb"] = (
        pd.to_numeric(clean["data_transfer_mb"], errors="coerce").fillna(0).clip(lower=0).round(2)
    )

    if has_ground_truth:
        clean["is_anomaly"] = (
            pd.to_numeric(clean["is_anomaly"], errors="coerce").fillna(0).astype(int).clip(0, 1)
        )

    clean = clean.sort_values("timestamp").reset_index(drop=True)
    return clean


def generate_synthetic_logs(
    num_logs: int = 5000,
    num_users: int = 200,
    anomaly_ratio: float = 0.09,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic enterprise security logs with ~9% injected insider-threat anomalies.

    Returns a cleaned DataFrame containing all 11 standard columns plus an
    internal `is_anomaly` (0/1) column used for ML training/evaluation.
    """
    rng = np.random.default_rng(seed)

    num_logs = int(np.clip(num_logs, 1000, 10000))
    num_anomalies = max(1, int(round(num_logs * anomaly_ratio)))
    num_normal = num_logs - num_anomalies

    users = [f"USR{i:03d}" for i in range(1, num_users + 1)]
    # Designate a small group of high-risk insider users (~12% of users)
    risky_users = users[: max(10, int(num_users * 0.12))]

    normal_destinations = [
        "internal",
        "/shared/docs",
        "/projects",
        "/hr-portal",
        "/finance-reports",
        "intranet.corp.local",
        "mail.corp.local",
        "git.corp.local",
    ]
    suspicious_destinations = [
        "external-share.com",
        "unknown-upload.net",
        "suspicious-domain.com",
        "restricted-data-hub.com",
        "cloud-drop.io",
        "leak-data.ru",
        "/restricted-data",
    ]
    log_sources = ["authentication_log", "firewall_log", "system_log", "audit_log", "vpn_log"]
    event_types_normal = ["login", "file_access", "network_transfer", "logout", "vpn_session"]

    base_time = datetime(2026, 11, 1, 8, 0, 0)

    # --- Normal logs ---
    normal_user_ids = rng.choice(users, size=num_normal)
    normal_days = rng.integers(0, 30, size=num_normal)
    normal_hours = rng.integers(8, 19, size=num_normal)
    normal_mins = rng.integers(0, 60, size=num_normal)
    normal_timestamps = [
        base_time + timedelta(days=int(d), hours=int(h - 8), minutes=int(m))
        for d, h, m in zip(normal_days, normal_hours, normal_mins)
    ]

    normal_events = rng.choice(event_types_normal, size=num_normal, p=[0.30, 0.32, 0.18, 0.12, 0.08])
    normal_failed = rng.choice([0, 1, 2], size=num_normal, p=[0.84, 0.12, 0.04])
    normal_status = np.where(normal_failed > 0, "failed", "success")
    normal_file_access = np.clip(rng.normal(loc=14, scale=8, size=num_normal), 0, 42).round().astype(int)
    normal_session = np.clip(rng.normal(loc=65, scale=35, size=num_normal), 5, 200).round(1)
    normal_transfer = np.clip(rng.gamma(shape=2.0, scale=12.0, size=num_normal), 0.5, 95.0).round(2)
    normal_ips = [f"192.168.{rng.integers(1, 5)}.{rng.integers(10, 250)}" for _ in range(num_normal)]
    normal_dest = rng.choice(normal_destinations, size=num_normal)
    normal_src = rng.choice(log_sources, size=num_normal)

    normal_df = pd.DataFrame(
        {
            "timestamp": normal_timestamps,
            "user_id": normal_user_ids,
            "event_type": normal_events,
            "login_status": normal_status,
            "file_access_count": normal_file_access,
            "failed_login_count": normal_failed,
            "session_duration_minutes": normal_session,
            "data_transfer_mb": normal_transfer,
            "source_ip": normal_ips,
            "destination": normal_dest,
            "log_source": normal_src,
            "is_anomaly": np.zeros(num_normal, dtype=int),
        }
    )

    # --- Injected Anomalous Logs (~9%) across 5 realistic insider-threat scenarios ---
    scenarios = rng.choice(
        ["exfiltration", "brute_force", "mass_file_access", "long_session_exfil", "subtle_multi_anomaly"],
        size=num_anomalies,
        p=[0.26, 0.22, 0.20, 0.18, 0.14],
    )

    anom_rows = []
    for scenario in scenarios:
        # 75% of anomalies come from the risky_users cohort to make Top 10 Riskiest Users realistic
        uid = rng.choice(risky_users) if rng.random() < 0.75 else rng.choice(users)
        day = int(rng.integers(0, 30))
        # Anomalies often happen after hours or late night
        hour = int(rng.choice([0, 1, 2, 3, 4, 21, 22, 23, 14, 15], p=[0.14, 0.14, 0.14, 0.12, 0.10, 0.08, 0.08, 0.08, 0.06, 0.06]))
        minute = int(rng.integers(0, 60))
        ts = base_time + timedelta(days=day, hours=hour - 8, minutes=minute)
        ip = f"10.0.{rng.integers(1, 10)}.{rng.integers(10, 250)}"

        if scenario == "exfiltration":
            event_type = "network_transfer"
            login_status = "success"
            file_access = int(rng.integers(35, 95))
            failed_login = int(rng.integers(0, 3))
            session_dur = round(float(rng.uniform(90, 260)), 1)
            data_mb = round(float(rng.uniform(175, 950)), 2)
            dest = str(rng.choice(suspicious_destinations))
            log_src = "firewall_log"
        elif scenario == "brute_force":
            event_type = "login"
            login_status = "failed"
            file_access = int(rng.integers(0, 25))
            failed_login = int(rng.integers(4, 15))
            session_dur = round(float(rng.uniform(15, 140)), 1)
            data_mb = round(float(rng.uniform(5, 90)), 2)
            dest = "internal"
            log_src = "authentication_log"
        elif scenario == "mass_file_access":
            event_type = "file_access"
            login_status = "success"
            file_access = int(rng.integers(65, 180))
            failed_login = int(rng.integers(0, 4))
            session_dur = round(float(rng.uniform(80, 280)), 1)
            data_mb = round(float(rng.uniform(60, 320)), 2)
            dest = "/restricted-data"
            log_src = "system_log"
        elif scenario == "long_session_exfil":
            event_type = "vpn_session"
            login_status = "success"
            file_access = int(rng.integers(45, 110))
            failed_login = int(rng.integers(1, 5))
            session_dur = round(float(rng.uniform(310, 540)), 1)
            data_mb = round(float(rng.uniform(95, 420)), 2)
            dest = str(rng.choice(suspicious_destinations))
            log_src = "vpn_log"
        else:
            # Subtle multi-feature anomaly: stays just under individual rule thresholds
            # so ML layer demonstrates value beyond rigid rules.
            event_type = "file_access"
            login_status = "success"
            file_access = int(rng.integers(48, 59))
            failed_login = 3
            session_dur = round(float(rng.uniform(230, 295)), 1)
            data_mb = round(float(rng.uniform(115, 148)), 2)
            dest = str(rng.choice(suspicious_destinations))
            log_src = "audit_log"

        anom_rows.append(
            {
                "timestamp": ts,
                "user_id": uid,
                "event_type": event_type,
                "login_status": login_status,
                "file_access_count": file_access,
                "failed_login_count": failed_login,
                "session_duration_minutes": session_dur,
                "data_transfer_mb": data_mb,
                "source_ip": ip,
                "destination": dest,
                "log_source": log_src,
                "is_anomaly": 1,
            }
        )

    anom_df = pd.DataFrame(anom_rows)
    combined = pd.concat([normal_df, anom_df], ignore_index=True)
    return clean_logs(combined)


def apply_rule_based_detection(df: pd.DataFrame) -> pd.DataFrame:
    """Layer 1: Apply client-specified rule-based detection thresholds.

    Flags a log if any of the following hold:
    - failed_login_count >= 4
    - data_transfer_mb >= 150
    - file_access_count >= 60
    - session_duration_minutes >= 300 AND data_transfer_mb >= 80
    """
    result = df.copy()

    cond_failed = result["failed_login_count"] >= RULE_FAILED_LOGIN_THRESHOLD
    cond_transfer = result["data_transfer_mb"] >= RULE_DATA_TRANSFER_THRESHOLD
    cond_files = result["file_access_count"] >= RULE_FILE_ACCESS_THRESHOLD
    cond_long_session = (
        (result["session_duration_minutes"] >= RULE_SESSION_DURATION_THRESHOLD)
        & (result["data_transfer_mb"] >= RULE_SESSION_DATA_THRESHOLD)
    )

    result["rule_failed_login"] = cond_failed
    result["rule_data_transfer"] = cond_transfer
    result["rule_file_access"] = cond_files
    result["rule_long_session_transfer"] = cond_long_session

    result["rule_trigger_count"] = (
        cond_failed.astype(int)
        + cond_transfer.astype(int)
        + cond_files.astype(int)
        + cond_long_session.astype(int)
    )
    result["rule_flag"] = (result["rule_trigger_count"] > 0).astype(int)

    reasons_list = []
    for f_login, d_trans, f_acc, l_sess, fl_val, dt_val, fa_val, sd_val in zip(
        cond_failed,
        cond_transfer,
        cond_files,
        cond_long_session,
        result["failed_login_count"],
        result["data_transfer_mb"],
        result["file_access_count"],
        result["session_duration_minutes"],
    ):
        reasons = []
        if f_login:
            reasons.append(f"failed_login_count ({fl_val}) >= {RULE_FAILED_LOGIN_THRESHOLD}")
        if d_trans:
            reasons.append(f"data_transfer_mb ({dt_val:.1f}) >= {int(RULE_DATA_TRANSFER_THRESHOLD)}")
        if f_acc:
            reasons.append(f"file_access_count ({fa_val}) >= {RULE_FILE_ACCESS_THRESHOLD}")
        if l_sess:
            reasons.append(
                f"session_duration ({sd_val:.1f}m >= {int(RULE_SESSION_DURATION_THRESHOLD)}) "
                f"& data_transfer ({dt_val:.1f}MB >= {int(RULE_SESSION_DATA_THRESHOLD)})"
            )
        reasons_list.append("; ".join(reasons) if reasons else "None")

    result["rule_reasons"] = reasons_list
    return result


def classify_risk_level(score: float) -> str:
    """Map numeric risk score (0–100) to categorical risk level."""
    if score <= 30:
        return "Low"
    if score <= 60:
        return "Medium"
    if score <= 80:
        return "High"
    return "Critical"


def compute_intelligent_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Combine Layer 1 rule flags, Layer 2 ML anomalies, and normalized features into a 0–100 risk score.

    Score components (max 100):
    - Layer 1 Rule-Based contribution: up to 35 pts
        * 25 pts if any rule triggered + up to 10 pts for additional rules triggered
    - Layer 2 ML Anomaly contribution: up to 40 pts
        * 25 pts if ML flagged anomaly + up to 15 pts from normalized ML anomaly score
    - Normalized Behavioral Features contribution: up to 25 pts
        * Weighted normalized values of the 4 numeric features (capped at 99th percentile
          or domain upper bound to preserve separation)
    """
    scored = df.copy()

    # 1. Rule component (0..35)
    rule_flag = scored["rule_flag"].astype(float)
    extra_rules = np.clip(scored["rule_trigger_count"].astype(float) - 1.0, 0.0, 2.0) / 2.0
    rule_pts = rule_flag * 25.0 + extra_rules * 10.0

    # 2. ML component (0..40)
    ml_flag = scored["ml_anomaly"].astype(float)
    raw_ml_score = pd.to_numeric(scored["ml_anomaly_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    s_min, s_max = float(np.min(raw_ml_score)), float(np.max(raw_ml_score))
    if s_max > s_min:
        ml_norm = (raw_ml_score - s_min) / (s_max - s_min)
    else:
        ml_norm = np.zeros_like(raw_ml_score)
    ml_pts = ml_flag * 25.0 + np.clip(ml_norm, 0.0, 1.0) * 15.0

    # 3. Normalized numeric feature component (0..25)
    # Use domain-aware robust ceilings so extreme single outliers don't flatten scores
    ceilings = {
        "data_transfer_mb": max(float(scored["data_transfer_mb"].quantile(0.99)), 200.0),
        "file_access_count": max(float(scored["file_access_count"].quantile(0.99)), 80.0),
        "failed_login_count": max(float(scored["failed_login_count"].quantile(0.99)), 6.0),
        "session_duration_minutes": max(float(scored["session_duration_minutes"].quantile(0.99)), 360.0),
    }
    weights = {
        "data_transfer_mb": 0.35,
        "file_access_count": 0.25,
        "failed_login_count": 0.25,
        "session_duration_minutes": 0.15,
    }

    feat_norm = np.zeros(len(scored), dtype=float)
    for col, weight in weights.items():
        vals = scored[col].to_numpy(dtype=float)
        norm_col = np.clip(vals / ceilings[col], 0.0, 1.0)
        feat_norm += weight * norm_col
    feat_pts = feat_norm * 25.0

    total_score = np.clip(rule_pts + ml_pts + feat_pts, 0.0, 100.0).round(1)
    scored["risk_score"] = total_score
    scored["risk_level"] = scored["risk_score"].apply(classify_risk_level)

    return scored


def summarize_user_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-user behavioral summary including rule flags, ML anomalies, and risk scores."""
    summary = (
        df.groupby("user_id")
        .agg(
            total_events=("event_type", "count"),
            total_login_count=("event_type", lambda x: int((x == "login").sum())),
            failed_login_count=("failed_login_count", "sum"),
            avg_session_duration=("session_duration_minutes", "mean"),
            total_file_access=("file_access_count", "sum"),
            total_data_transfer_mb=("data_transfer_mb", "sum"),
            rule_flags=("rule_flag", "sum"),
            ml_anomalies=("ml_anomaly", "sum"),
            avg_risk_score=("risk_score", "mean"),
            max_risk_score=("risk_score", "max"),
            critical_events=("risk_level", lambda x: int((x == "Critical").sum())),
        )
        .reset_index()
    )

    late_night = (
        df[(df["timestamp"].dt.hour >= 0) & (df["timestamp"].dt.hour < 5)]
        .groupby("user_id")
        .size()
        .reset_index(name="late_night_events")
    )
    summary = summary.merge(late_night, on="user_id", how="left")
    summary["late_night_events"] = summary["late_night_events"].fillna(0).astype(int)

    summary["avg_session_duration"] = summary["avg_session_duration"].round(1)
    summary["total_data_transfer_mb"] = summary["total_data_transfer_mb"].round(2)
    summary["avg_risk_score"] = summary["avg_risk_score"].round(1)
    summary["max_risk_score"] = summary["max_risk_score"].round(1)

    return summary.sort_values(
        by=["max_risk_score", "avg_risk_score", "critical_events"],
        ascending=False,
    ).reset_index(drop=True)


def get_top_riskiest_users(user_summary: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N riskiest users ranked by combined risk severity."""
    ranked = user_summary.copy()
    ranked["user_risk_index"] = (
        ranked["max_risk_score"] * 0.50
        + ranked["avg_risk_score"] * 0.30
        + np.clip(ranked["critical_events"] * 4.0, 0.0, 20.0)
    ).round(1)
    return (
        ranked.sort_values(
            by=["user_risk_index", "critical_events", "max_risk_score"],
            ascending=False,
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def get_rule_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Return counts for each Layer 1 detection rule."""
    rows = [
        ("Failed Logins >= 4", int(df["rule_failed_login"].sum())),
        ("Data Transfer >= 150 MB", int(df["rule_data_transfer"].sum())),
        ("File Access >= 60", int(df["rule_file_access"].sum())),
        ("Session >= 300m & Transfer >= 80 MB", int(df["rule_long_session_transfer"].sum())),
    ]
    return pd.DataFrame(rows, columns=["Rule", "Flagged Events"])


def compute_eda_summary(df: pd.DataFrame) -> Tuple[Tuple[int, int], pd.DataFrame, pd.DataFrame]:
    """Return dataset shape, missing values summary, and descriptive statistics."""
    core_cols = [c for c in EXPECTED_COLUMNS if c in df.columns]
    core_df = df[core_cols]

    missing_df = pd.DataFrame(
        {
            "Column": core_cols,
            "Data Type": [str(core_df[c].dtype) for c in core_cols],
            "Missing Count": [int(core_df[c].isna().sum()) for c in core_cols],
            "Missing %": [round(float(core_df[c].isna().mean() * 100), 2) for c in core_cols],
            "Unique Values": [int(core_df[c].nunique()) for c in core_cols],
        }
    )

    stats_df = core_df[NUMERIC_FEATURES].describe().T.round(2).reset_index()
    stats_df = stats_df.rename(columns={"index": "Feature"})

    return core_df.shape, missing_df, stats_df
