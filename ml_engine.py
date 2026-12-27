"""Machine Learning Anomaly Detection Engine (Layer 2).

Features:
- Uses 4 numeric behavioral features:
  file_access_count, failed_login_count, session_duration_minutes, data_transfer_mb
- 70% training / 30% testing split
- SMOTE oversampling applied strictly on the training set
- Compares 3 algorithms: Isolation Forest, One-Class SVM, K-Means
- Automatically selects the best algorithm by F1 / ROC-AUC
- Saves trained model artifacts to `artifacts/` using joblib
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from utils import NUMERIC_FEATURES

DEFAULT_ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


class AnomalyModelWrapper:
    """Unified picklable wrapper around Isolation Forest, One-Class SVM, or K-Means."""

    def __init__(
        self,
        name: str,
        model: Any,
        threshold: float = 0.0,
        anomaly_cluster: Optional[int] = None,
    ) -> None:
        self.name = name
        self.model = model
        self.threshold = float(threshold)
        self.anomaly_cluster = anomaly_cluster

    def anomaly_scores(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return continuous anomaly scores where higher values mean more anomalous."""
        if self.name in ("Isolation Forest", "One-Class SVM"):
            return -np.asarray(self.model.decision_function(X_scaled), dtype=float)
        if self.name == "K-Means":
            centers = self.model.cluster_centers_
            anom_idx = 1 if self.anomaly_cluster is None else int(self.anomaly_cluster)
            norm_idx = 1 - anom_idx
            dist_normal = np.linalg.norm(X_scaled - centers[norm_idx], axis=1)
            dist_anom = np.linalg.norm(X_scaled - centers[anom_idx], axis=1)
            return dist_normal - dist_anom
        raise ValueError(f"Unsupported model type: {self.name}")

    def predict(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return binary anomaly predictions (1 = anomaly, 0 = normal)."""
        scores = self.anomaly_scores(X_scaled)
        return (scores >= self.threshold).astype(int)


def _calibrate_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    """Find the anomaly score threshold maximizing F1-score on the training set."""
    if len(np.unique(y_true)) < 2:
        return float(np.percentile(scores, 91))

    quantiles = np.linspace(0.05, 0.98, 120)
    candidates = np.unique(np.quantile(scores, quantiles))

    best_f1 = -1.0
    best_thresh = float(np.median(scores))
    for thresh in candidates:
        preds = (scores >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh


def _train_three_models(
    X_train_res: np.ndarray,
    y_train_res: np.ndarray,
    random_state: int = 42,
) -> Dict[str, AnomalyModelWrapper]:
    """Train Isolation Forest, One-Class SVM, and K-Means using the SMOTE-balanced training data."""
    rng = np.random.default_rng(random_state)

    normal_mask = y_train_res == 0
    X_normal = X_train_res[normal_mask] if np.any(normal_mask) else X_train_res

    models: Dict[str, AnomalyModelWrapper] = {}

    # 1. Isolation Forest (learns normal profile, calibrated on SMOTE-balanced training set)
    iso = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_normal)
    iso_wrapper = AnomalyModelWrapper("Isolation Forest", iso)
    iso_wrapper.threshold = _calibrate_threshold(iso_wrapper.anomaly_scores(X_train_res), y_train_res)
    models["Isolation Forest"] = iso_wrapper

    # 2. One-Class SVM (subsamples normal class if very large to keep Ubuntu VM runtime snappy)
    max_svm_samples = 3000
    if len(X_normal) > max_svm_samples:
        idx = rng.choice(len(X_normal), size=max_svm_samples, replace=False)
        X_svm_fit = X_normal[idx]
    else:
        X_svm_fit = X_normal

    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    ocsvm.fit(X_svm_fit)
    svm_wrapper = AnomalyModelWrapper("One-Class SVM", ocsvm)
    svm_wrapper.threshold = _calibrate_threshold(svm_wrapper.anomaly_scores(X_train_res), y_train_res)
    models["One-Class SVM"] = svm_wrapper

    # 3. K-Means (2 clusters fitted directly on SMOTE-balanced training set)
    kmeans = KMeans(n_clusters=2, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_train_res)

    # Identify which cluster corresponds to anomalous logs
    c0_rate = float(y_train_res[clusters == 0].mean()) if np.any(clusters == 0) else 0.0
    c1_rate = float(y_train_res[clusters == 1].mean()) if np.any(clusters == 1) else 0.0
    if c0_rate != c1_rate:
        anom_cluster = 1 if c1_rate > c0_rate else 0
    else:
        anom_cluster = 1 if np.sum(clusters == 1) < np.sum(clusters == 0) else 0

    km_wrapper = AnomalyModelWrapper("K-Means", kmeans, anomaly_cluster=anom_cluster)
    km_wrapper.threshold = _calibrate_threshold(km_wrapper.anomaly_scores(X_train_res), y_train_res)
    models["K-Means"] = km_wrapper

    return models


def _evaluate_model(
    wrapper: AnomalyModelWrapper,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix on the 30% test set."""
    scores = wrapper.anomaly_scores(X_test_scaled)
    preds = wrapper.predict(X_test_scaled)

    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))

    if len(np.unique(y_test)) == 2 and len(np.unique(scores)) > 1:
        roc_auc = float(roc_auc_score(y_test, scores))
    else:
        roc_auc = 0.5

    cm = confusion_matrix(y_test, preds, labels=[0, 1])

    # Composite ranking metric combining F1 and ROC-AUC
    selection_score = 0.5 * f1 + 0.5 * roc_auc

    return {
        "Algorithm": wrapper.name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4),
        "Selection Score": round(selection_score, 4),
        "confusion_matrix": cm.tolist(),
    }


def save_artifacts(
    best_model: AnomalyModelWrapper,
    scaler: StandardScaler,
    all_models: Dict[str, AnomalyModelWrapper],
    metadata: Dict[str, Any],
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
) -> Dict[str, str]:
    """Persist trained models, scaler, and run metadata to artifacts/ via joblib."""
    os.makedirs(artifacts_dir, exist_ok=True)
    paths = {
        "best_model": os.path.join(artifacts_dir, "best_model.joblib"),
        "scaler": os.path.join(artifacts_dir, "scaler.joblib"),
        "all_models": os.path.join(artifacts_dir, "all_models.joblib"),
        "metadata": os.path.join(artifacts_dir, "metadata.joblib"),
    }
    joblib.dump(best_model, paths["best_model"])
    joblib.dump(scaler, paths["scaler"])
    joblib.dump(all_models, paths["all_models"])
    joblib.dump(metadata, paths["metadata"])
    return paths


def load_saved_artifacts(artifacts_dir: str = DEFAULT_ARTIFACTS_DIR) -> Optional[Dict[str, Any]]:
    """Load previously saved artifacts if available."""
    best_path = os.path.join(artifacts_dir, "best_model.joblib")
    scaler_path = os.path.join(artifacts_dir, "scaler.joblib")
    meta_path = os.path.join(artifacts_dir, "metadata.joblib")
    if not (os.path.exists(best_path) and os.path.exists(scaler_path)):
        return None
    return {
        "best_model": joblib.load(best_path),
        "scaler": joblib.load(scaler_path),
        "metadata": joblib.load(meta_path) if os.path.exists(meta_path) else {},
    }


def run_ml_pipeline(
    df: pd.DataFrame,
    artifacts_dir: str = DEFAULT_ARTIFACTS_DIR,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute Layer 2 ML pipeline on the provided log DataFrame.

    Steps:
    1. Extract the 4 numeric features.
    2. Split 70% train / 30% test.
    3. Scale features with StandardScaler (fit on train only).
    4. Apply SMOTE on the training set only.
    5. Train & compare Isolation Forest, One-Class SVM, and K-Means on the 30% test set.
    6. Select the best algorithm by F1 / ROC-AUC.
    7. Predict anomalies across all logs and save artifacts via joblib.
    """
    result_df = df.copy()
    X = result_df[NUMERIC_FEATURES].to_numpy(dtype=float)

    if "is_anomaly" in result_df.columns:
        y = result_df["is_anomaly"].astype(int).to_numpy()
        label_source = "Ground Truth (Synthetic Injected Labels)"
    else:
        y = result_df["rule_flag"].astype(int).to_numpy()
        label_source = "Proxy Labels (Layer 1 Rule Flags)"

    unique_classes, class_counts = np.unique(y, return_counts=True)
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0
    can_split_supervised = len(unique_classes) == 2 and len(y) >= 10 and min_class_count >= 2

    if can_split_supervised:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=random_state,
            stratify=y,
        )
    else:
        # Edge-case fallback for very small or single-class uploads
        split_idx = max(1, int(len(X) * 0.70))
        X_train, X_test = X[:split_idx], X[split_idx:] if split_idx < len(X) else X
        y_train, y_test = y[:split_idx], y[split_idx:] if split_idx < len(y) else y

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    # Record training class balance before SMOTE
    train_norm_before = int(np.sum(y_train == 0))
    train_anom_before = int(np.sum(y_train == 1))

    # Apply SMOTE strictly on the training set
    smote_applied = False
    smote_note = "Not applied (insufficient minority samples)"
    if train_anom_before >= 2 and train_norm_before >= 2 and train_anom_before != train_norm_before:
        minority_count = min(train_norm_before, train_anom_before)
        k_neighbors = min(5, minority_count - 1)
        smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
        smote_applied = True
        smote_note = f"SMOTE applied on training set only (k_neighbors={k_neighbors})"
    else:
        X_train_res, y_train_res = X_train_scaled, y_train

    train_norm_after = int(np.sum(y_train_res == 0))
    train_anom_after = int(np.sum(y_train_res == 1))

    # Train and evaluate all 3 algorithms
    models = _train_three_models(X_train_res, y_train_res, random_state=random_state)

    evaluations: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, List[List[int]]] = {}
    for name, wrapper in models.items():
        metrics = _evaluate_model(wrapper, X_test_scaled, y_test)
        confusion_matrices[name] = metrics.pop("confusion_matrix")
        evaluations.append(metrics)

    comparison_df = pd.DataFrame(evaluations).sort_values(
        by=["Selection Score", "F1-Score", "ROC-AUC"],
        ascending=False,
    ).reset_index(drop=True)

    best_algo_name = str(comparison_df.loc[0, "Algorithm"])
    best_model = models[best_algo_name]

    comparison_df["Selected"] = comparison_df["Algorithm"].apply(
        lambda a: "Best" if a == best_algo_name else ""
    )

    # Run predictions across all logs using the winning algorithm
    result_df["ml_anomaly"] = best_model.predict(X_all_scaled)
    result_df["ml_anomaly_score"] = np.round(best_model.anomaly_scores(X_all_scaled), 4)

    metadata: Dict[str, Any] = {
        "best_algorithm": best_algo_name,
        "best_f1": float(comparison_df.loc[0, "F1-Score"]),
        "best_roc_auc": float(comparison_df.loc[0, "ROC-AUC"]),
        "features": list(NUMERIC_FEATURES),
        "label_source": label_source,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "smote_applied": smote_applied,
        "smote_note": smote_note,
        "class_balance": {
            "full_normal": int(np.sum(y == 0)),
            "full_anomaly": int(np.sum(y == 1)),
            "train_before_normal": train_norm_before,
            "train_before_anomaly": train_anom_before,
            "train_after_normal": train_norm_after,
            "train_after_anomaly": train_anom_after,
            "test_normal": int(np.sum(y_test == 0)),
            "test_anomaly": int(np.sum(y_test == 1)),
        },
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    artifact_paths = save_artifacts(
        best_model=best_model,
        scaler=scaler,
        all_models=models,
        metadata=metadata,
        artifacts_dir=artifacts_dir,
    )

    ml_report: Dict[str, Any] = {
        "best_algorithm": best_algo_name,
        "comparison_df": comparison_df,
        "confusion_matrices": confusion_matrices,
        "metadata": metadata,
        "artifact_paths": artifact_paths,
    }

    return result_df, ml_report
