"""Simple Wazuh JSON Alert Parser.

Parses Wazuh alert JSON files (JSON array, newline-delimited NDJSON, or
Elasticsearch-style `hits.hits` / `alerts` wrapper) directly into the
11-column CSV schema required by the Insider Threat Detection System.

No full Wazuh installation is required.
"""

from __future__ import annotations

import json
from typing import Any, Dict, IO, List, Union

import pandas as pd

from utils import EXPECTED_COLUMNS, clean_logs


def _extract_records(raw_text: str) -> List[Dict[str, Any]]:
    """Parse JSON text supporting JSON array, wrapper objects, or NDJSON lines."""
    text = raw_text.strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)]
        if isinstance(parsed, dict):
            if "alerts" in parsed and isinstance(parsed["alerts"], list):
                return [r for r in parsed["alerts"] if isinstance(r, dict)]
            if "hits" in parsed and isinstance(parsed["hits"], dict):
                hits = parsed["hits"].get("hits", [])
                return [
                    h.get("_source", h)
                    for h in hits
                    if isinstance(h, dict)
                ]
            return [parsed]
    except json.JSONDecodeError:
        pass

    # Fallback: newline-delimited JSON (Wazuh alerts.json format)
    records: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj.get("_source", obj))
        except json.JSONDecodeError:
            continue
    return records


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _map_wazuh_alert(alert: Dict[str, Any]) -> Dict[str, Any]:
    """Map a single Wazuh alert JSON object into the 11-column log schema."""
    rule = alert.get("rule", {}) if isinstance(alert.get("rule"), dict) else {}
    data = alert.get("data", {}) if isinstance(alert.get("data"), dict) else {}
    agent = alert.get("agent", {}) if isinstance(alert.get("agent"), dict) else {}
    syscheck = alert.get("syscheck", {}) if isinstance(alert.get("syscheck"), dict) else {}

    groups = [str(g).lower() for g in rule.get("groups", [])] if isinstance(rule.get("groups"), list) else []
    rule_desc = str(rule.get("description", "")).lower()
    rule_level = _safe_int(rule.get("level", 3), 3)

    timestamp = alert.get("timestamp") or alert.get("@timestamp") or "2026-11-01T09:00:00Z"

    # Extract user ID
    user_id = (
        data.get("dstuser")
        or data.get("srcuser")
        or data.get("user")
        or alert.get("user_id")
        or agent.get("name")
        or "USR_WAZUH"
    )

    # Infer event_type
    explicit_event = data.get("event_type") or alert.get("event_type")
    if explicit_event:
        event_type = str(explicit_event)
    elif any(g in groups for g in ["authentication_failed", "authentication_success", "sshd", "pam", "authentication"]):
        event_type = "login"
    elif syscheck or any(g in groups for g in ["syscheck", "fim", "file_access"]):
        event_type = "file_access"
    elif any(g in groups for g in ["firewall", "netflow", "exfiltration", "proxy", "network"]):
        event_type = "network_transfer"
    elif "vpn" in groups or "vpn" in rule_desc:
        event_type = "vpn_session"
    else:
        event_type = "system_event"

    # Infer login_status
    explicit_status = data.get("login_status") or alert.get("login_status")
    if explicit_status:
        login_status = str(explicit_status)
    elif "authentication_failed" in groups or "failed" in rule_desc or "invalid" in rule_desc:
        login_status = "failed"
    else:
        login_status = "success"

    # Extract numeric behavioral metrics (with sensible defaults from Wazuh fields)
    failed_login_count = _safe_int(
        data.get("failed_login_count", data.get("auth_failures", 0)),
        0,
    )
    if failed_login_count == 0 and login_status == "failed":
        failed_login_count = max(1, _safe_int(rule.get("frequency", 1), 1))

    file_access_count = _safe_int(
        data.get("file_access_count", syscheck.get("files_accessed", 0)),
        0,
    )
    if file_access_count == 0 and event_type == "file_access":
        file_access_count = 15 if rule_level < 7 else 75

    session_duration_minutes = _safe_float(
        data.get("session_duration_minutes", data.get("duration_minutes", 0.0)),
        0.0,
    )
    if session_duration_minutes == 0.0:
        session_duration_minutes = float(data.get("duration_seconds", 0.0)) / 60.0
    if session_duration_minutes == 0.0:
        session_duration_minutes = 45.0 if rule_level < 7 else 180.0

    data_transfer_mb = _safe_float(data.get("data_transfer_mb", 0.0), 0.0)
    if data_transfer_mb == 0.0 and "bytes_out" in data:
        data_transfer_mb = round(_safe_float(data.get("bytes_out"), 0.0) / (1024 * 1024), 2)

    source_ip = (
        data.get("srcip")
        or data.get("source_ip")
        or agent.get("ip")
        or "192.168.1.100"
    )
    destination = (
        data.get("dstip")
        or data.get("destination")
        or data.get("url")
        or syscheck.get("path")
        or "internal"
    )
    log_source = (
        alert.get("location")
        or (alert.get("decoder", {}).get("name") if isinstance(alert.get("decoder"), dict) else None)
        or "wazuh_json"
    )

    row: Dict[str, Any] = {
        "timestamp": timestamp,
        "user_id": str(user_id),
        "event_type": event_type,
        "login_status": login_status,
        "file_access_count": file_access_count,
        "failed_login_count": failed_login_count,
        "session_duration_minutes": round(session_duration_minutes, 1),
        "data_transfer_mb": round(data_transfer_mb, 2),
        "source_ip": str(source_ip),
        "destination": str(destination),
        "log_source": f"wazuh:{log_source}" if not str(log_source).startswith("wazuh") else str(log_source),
    }

    if "is_anomaly" in alert:
        row["is_anomaly"] = _safe_int(alert["is_anomaly"], 0)

    return row


def parse_wazuh_json(source: Union[str, bytes, IO]) -> pd.DataFrame:
    """Parse a Wazuh JSON file path, bytes, or uploaded file-like object into the standard 11-column DataFrame."""
    if isinstance(source, bytes):
        raw_text = source.decode("utf-8", errors="replace")
    elif isinstance(source, str):
        # Could be a filepath or raw JSON string
        if source.lstrip().startswith(("{", "[")):
            raw_text = source
        else:
            with open(source, "r", encoding="utf-8") as fh:
                raw_text = fh.read()
    else:
        content = source.read()
        raw_text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else str(content)

    records = _extract_records(raw_text)
    if not records:
        raise ValueError("No valid Wazuh JSON alert records found in the uploaded file.")

    mapped = [_map_wazuh_alert(rec) for rec in records]
    df = pd.DataFrame(mapped)

    # Ensure exact standard column order (plus optional is_anomaly if present)
    cols = list(EXPECTED_COLUMNS) + (["is_anomaly"] if "is_anomaly" in df.columns else [])
    df = df[cols]
    return clean_logs(df)
