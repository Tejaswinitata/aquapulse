"""Train + evaluate the risk model.   Usage:  python train_model.py
Outputs: models/risk_model.joblib and reports/metrics.json (shown on the dashboard)."""
import json, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit

from src.dataset import make_runs, runs_to_frame, feature_columns, CLASSES, HORIZON, STEP_MIN
from src.model import make_model, metrics, lead_time_report, save_bundle
from src.explain import evaluate_explanations

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

t0 = time.time()
runs = make_runs(n_per_combo=40)
print(f"{len(runs)} simulated runs (3 species x 4 scenarios x 40)")

# split BY RUN: the test ponds are never seen in training
ids = np.array([r["run_id"] for r in runs])
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0).split(ids, groups=ids))
train_runs = [runs[i] for i in tr_idx]
test_runs = [runs[i] for i in te_idx]

train = runs_to_frame(train_runs)
test = runs_to_frame(test_runs)
feats = feature_columns(train)
print(f"train rows {len(train)} | test rows {len(test)} | features {len(feats)}")
print("test class counts (next 30 min):", test["risk_next"].value_counts().sort_index().to_dict())

report = {"horizon_minutes": HORIZON * STEP_MIN, "n_runs": len(runs), "train_rows": len(train),
          "test_rows": len(test), "classes": CLASSES}

# 1) baseline: "the risk in 30 min will be the same as now"
report["baseline_persistence"] = metrics(test["risk_next"], test["risk_now"])
report["baseline_persistence"]["lead"] = lead_time_report(test, test["risk_now"].values)

# 2) random forest, forecasting risk 30 min ahead
rf = make_model().fit(train[feats], train["risk_next"])
pred = rf.predict(test[feats])
report["random_forest_forecast"] = metrics(test["risk_next"], pred)
report["random_forest_forecast"]["lead"] = lead_time_report(test, pred)

# 3) gradient boosting (alternative to XGBoost, same family)
gb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.1, class_weight="balanced",
                                    random_state=0).fit(train[feats], train["risk_next"])
pred_gb = gb.predict(test[feats])
report["gradient_boosting_forecast"] = metrics(test["risk_next"], pred_gb)
report["gradient_boosting_forecast"]["lead"] = lead_time_report(test, pred_gb)

# 4) sanity model: classify the CURRENT risk (expected to be near-perfect: it only re-learns the rules)
rf_now = make_model().fit(train[feats], train["risk_now"])
report["random_forest_current_risk"] = metrics(test["risk_now"], rf_now.predict(test[feats]))

# 5) robustness: same trained forecaster, noisier sensors (labels still from clean values)
report["noise_robustness"] = {}
for level in [0.5, 1.0, 2.0]:
    noisy = runs_to_frame(test_runs, noise_level=level)
    pn = rf.predict(noisy[feats])
    m = metrics(noisy["risk_next"], pn)
    report["noise_robustness"][str(level)] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                                              "critical_recall": m["per_class"]["Critical"]["recall"]}

# 6) per-species and per-scenario accuracy of the forecaster
t2 = test.assign(pred=pred)
report["by_species"] = {s: float((g["pred"] == g["risk_next"]).mean()) for s, g in t2.groupby("species")}
report["by_scenario"] = {s: float((g["pred"] == g["risk_next"]).mean()) for s, g in t2.groupby("scenario")}

# 7) do the explanations name the right cause? (occlusion always; SHAP if installed)
report["explanations"] = evaluate_explanations(rf, test, feats)

imp = sorted(zip(feats, rf.feature_importances_), key=lambda x: -x[1])[:10]
report["top_features"] = [{"feature": f, "importance": float(v)} for f, v in imp]

# final model for the dashboard: refit on ALL runs
full = runs_to_frame(runs)
final = make_model().fit(full[feats], full["risk_next"])
save_bundle(final, feats)
json.dump(report, open("reports/metrics.json", "w"), indent=2)

def line(name, m):
    pc = m["per_class"]
    print(f"{name:34} acc {m['accuracy']:.3f} | macroF1 {m['macro_f1']:.3f} | "
          f"Critical P {pc['Critical']['precision']:.2f} R {pc['Critical']['recall']:.2f} | "
          f"Warning R {pc['Warning']['recall']:.2f}")
print("\n=== forecast of risk 30 min ahead (unseen test ponds) ===")
line("baseline: same as now", report["baseline_persistence"])
line("Random Forest", report["random_forest_forecast"])
line("Gradient Boosting", report["gradient_boosting_forecast"])
print("\n=== sanity: classify CURRENT risk ===")
line("Random Forest (current)", report["random_forest_current_risk"])
print("\n=== early warning (incident runs / normal runs) ===")
for k in ["baseline_persistence", "random_forest_forecast", "gradient_boosting_forecast"]:
    print(k, report[k]["lead"])
print("\n=== noisy sensors ===")
for k, v in report["noise_robustness"].items():
    print("noise x", k, {a: round(b, 3) for a, b in v.items()})
print("\nby species :", {k: round(v, 3) for k, v in report["by_species"].items()})
print("by scenario:", {k: round(v, 3) for k, v in report["by_scenario"].items()})
print("top features:", [(d["feature"], round(d["importance"], 3)) for d in report["top_features"][:6]])
ex = report["explanations"]
print("explanations: top driver = injected cause (Critical forecasts):",
      round(ex["occlusion"]["critical_forecasts"]["top_driver_matches_cause"], 3), "| SHAP:", "installed" if ex["shap"] else "not installed (occlusion used)")
print("RF confusion matrix (rows=actual OK/Warning/Critical):", report["random_forest_forecast"]["confusion_matrix"])
print(f"\nSaved models/risk_model.joblib and reports/metrics.json  ({time.time()-t0:.0f}s)")
