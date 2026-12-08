"""Phase 3: risk model (forecasts the pond's risk level 30 minutes ahead)."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, f1_score)

from .dataset import CLASSES, HORIZON, STEP_MIN, build_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "risk_model.joblib"


def make_model():
    return RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=3,
                                  class_weight="balanced", n_jobs=-1, random_state=0)


def metrics(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def lead_time_report(frame, pred):
    """Early-warning value on incident runs: how many minutes BEFORE the pond actually turns
    Critical does the model first predict 'Critical 30 min ahead'? Plus false alarms on normal runs."""
    f = frame.assign(pred=pred).sort_values(["run_id", "ts"])
    leads, missed, false_alarm_runs, normal_runs = [], 0, 0, 0
    for _, g in f.groupby("run_id"):
        crit_now = np.where(g["risk_now"].values == 2)[0]
        alert = np.where(g["pred"].values == 2)[0]
        if g["scenario"].iloc[0] == "normal":
            normal_runs += 1
            false_alarm_runs += int(len(alert) > 0)
        elif len(crit_now):
            first_crit = crit_now[0]
            before = alert[alert <= first_crit]
            if len(before):
                leads.append((first_crit - before[0]) * STEP_MIN)
            else:
                missed += 1
    return {"incident_runs_with_critical": len(leads) + missed,
            "median_lead_minutes": float(np.median(leads)) if leads else None,
            "mean_lead_minutes": float(np.mean(leads)) if leads else None,
            "missed_incidents": missed,
            "normal_runs": normal_runs, "normal_runs_with_false_critical_alert": false_alarm_runs}


def save_bundle(model, features, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "horizon_min": HORIZON * STEP_MIN}, path)


def load_bundle(path=MODEL_PATH):
    return joblib.load(path) if Path(path).exists() else None


def predict_latest(bundle, df, species):
    """Forecast for the newest reading. df needs the last >= 7 readings (cleaned).
    Returns (class_name, {class: probability}) or None if there is not enough history."""
    if bundle is None or len(df) < 7:
        return None
    X = build_features(df.tail(12).reset_index(drop=True), species).iloc[[-1]]
    if any(c not in X.columns for c in bundle["features"]):
        return None          # model trained for a different species list: retrain
    feats = X[bundle["features"]]
    if feats.isna().any(axis=None):
        return None
    m = bundle["model"]
    proba = m.predict_proba(feats)[0]
    full = {c: 0.0 for c in CLASSES}
    for cls, pr in zip(m.classes_, proba):
        full[CLASSES[int(cls)]] = float(pr)
    return max(full, key=full.get), full
