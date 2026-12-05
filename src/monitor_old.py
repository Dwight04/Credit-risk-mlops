import os
import pandas as pd
import numpy as np
import requests
from pathlib import Path
import mlflow
import joblib
import json
from datetime import datetime
from evaluate import compute_psi

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

MODEL_DIR = Path("models")
DATA_DIR = Path("data")
REPORTS_DIR = Path("reports")
MONITOR_DIR = Path("reports/monitoring")
MONITOR_DIR.mkdir(parents=True, exist_ok=True)

PSI_THRESHOLDS = {"green": 0.1, "amber": 0.2, "red": 0.2}
AUC_DEGRADATION_THRESHOLD = 0.03

def load_baseline_scores():
    baseline_path = MODEL_DIR / "baseline_scores.npy"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline scores not found at {baseline_path}. Run train.py first.")
    return np.load(baseline_path)

def load_baseline_metrics():
    metrics_path = MODEL_DIR / "baseline_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Baseline metrics not found at {metrics_path}. Run train.py first.")
    with open(metrics_path, "r") as f:
        return json.load(f)

def interpret_psi(psi):
    if psi < PSI_THRESHOLDS["green"]:
        return "GREEN", "No significant change — model stable"
    elif psi < PSI_THRESHOLDS["amber"]:
        return "AMBER", "Moderate shift detected — monitor closely"
    else:
        return "RED", "Significant shift detected — retraining recommended"

def check_psi_drift(current_scores, baseline_scores):
    psi = compute_psi(expected=baseline_scores, actual=current_scores)
    status, message = interpret_psi(psi)
    return psi, status, message

def check_auc_degradation(current_auc, baseline_auc):
    degradation = baseline_auc - current_auc
    if degradation > AUC_DEGRADATION_THRESHOLD:
        return True, round(degradation, 4)
    return False, round(degradation, 4)

def trigger_retraining(reason):
    trigger_event = {
        "timestamp": datetime.now().isoformat(),
        "reason": reason,
        "action": "retraining_triggered",
        "status": "pending"
    }
    trigger_path = MONITOR_DIR / "retraining_trigger.json"
    with open(trigger_path, "w") as f:
        json.dump(trigger_event, f, indent=2)
    print(f"\n!!! RETRAINING TRIGGERED !!!")
    print(f"Reason: {reason}")

    repo = os.environ["GITHUB_REPOSITORY"]
    requests.post(
        f"https://api.github.com/repos/{repo}/dispatches",
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
        json={"event_type": "drift-detected"},
    ).raise_for_status()
    return trigger_event


def save_monitoring_report(report):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = MONITOR_DIR / f"monitoring_report_{timestamp}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    return report_path

def monitor(X_current, y_current):
    print("\n===== Model Monitoring =====")
    model = joblib.load(MODEL_DIR / "model.joblib")
    baseline_scores = load_baseline_scores()
    baseline_metrics = load_baseline_metrics()
    baseline_auc = baseline_metrics["auc"]
    current_scores = model.predict_proba(X_current)[:, 1]
    psi, psi_status, psi_message = check_psi_drift(current_scores, baseline_scores)
    print(f"\nPSI: {psi} | Status: {psi_status} | {psi_message}")
    from sklearn.metrics import roc_auc_score
    current_auc = round(roc_auc_score(y_current, current_scores), 4)

    retrain_needed, auc_drop = check_auc_degradation(current_auc, baseline_auc)
    print(f"AUC Drop: {auc_drop} | Retrain: {'YES' if retrain_needed else 'NO'}")
    retraining_triggered = False
    trigger_event = None
    if psi_status == "RED":
        trigger_event = trigger_retraining(reason=f"PSI threshold breached: PSI={psi}")
        retraining_triggered = True
    elif retrain_needed:
        trigger_event = trigger_retraining(reason=f"AUC degradation: drop={auc_drop}")
        retraining_triggered = True
    report = {
        "timestamp": datetime.now().isoformat(),
        "psi": psi, "psi_status": psi_status, "psi_message": psi_message,
        "baseline_auc": baseline_auc, "current_auc": current_auc,
        "auc_drop": auc_drop, "retraining_triggered": retraining_triggered,
        "trigger_event": trigger_event
    }
    report_path = save_monitoring_report(report)
    mlflow.set_experiment("credit-risk-scoring")
    with mlflow.start_run(run_name="monitoring"):
        mlflow.log_metric("psi", psi)
        mlflow.log_metric("current_auc", current_auc)
        mlflow.log_metric("auc_drop", auc_drop)
        mlflow.log_param("psi_status", psi_status)
        mlflow.log_param("retraining_triggered", retraining_triggered)
        mlflow.log_artifact(str(report_path))
    print("\n===== Monitoring Complete =====")
    return report

if __name__ == "__main__":
    from train import load_data, preprocess
    from sklearn.model_selection import train_test_split
    df = load_data()
    df = preprocess(df)
    TARGET = "SeriousDlqin2yrs"
    FEATURES = [c for c in df.columns if c != TARGET]
    X = df[FEATURES]
    y = df[TARGET]
    _, X_current, _, y_current = train_test_split(X, y, test_size=0.2, random_state=99, stratify=y)
    monitor(X_current, y_current)
