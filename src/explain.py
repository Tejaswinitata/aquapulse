"""Phase 4: explain WHY the model forecasts a risk (which parameter drives it).

Two interchangeable methods, both give one score per water parameter
(positive = pushes the forecast TOWARDS the predicted class):
  * SHAP (TreeExplainer on the Random Forest)   - used when `shap` is installed
  * Occlusion                                   - fallback: replace one parameter's features by a
                                                  healthy reference and see how much the predicted
                                                  class probability drops. Model-agnostic, no extra package.
Feature scores are summed per parameter (e.g. do, do_d6, do_margin ... -> Dissolved oxygen).
"""
import numpy as np
import pandas as pd

from . import simulator
from .dataset import CLASSES, build_features
from .thresholds import PARAMS, LABELS, SPECIES_THRESHOLDS

GROUPS = {
    "ph": ["ph", "ph_d6", "ph_margin"],
    "temperature": ["temperature", "temperature_d6", "temperature_d3", "temp_margin"],
    "do": ["do", "do_d6", "do_d3", "do_std6", "do_margin", "do_crit_margin"],
    "ammonia": ["ammonia", "ammonia_d6", "ammonia_d3", "ammonia_margin", "ammonia_crit_margin"],
    "turbidity": ["turbidity", "turbidity_d6", "turb_margin"],
}

_REF = {}
_EXPL = {}


def healthy_reference(species):
    """Median feature values of a healthy pond of this species (the 'what if it were fine' baseline)."""
    if species not in _REF:
        parts = [build_features(simulator.generate(species, 24, 10, "normal", seed=s, jitter=0.0), species).dropna()
                 for s in range(5)]
        _REF[species] = pd.concat(parts).median()
    return _REF[species]


def occlusion_scores(model, X, species):
    """(scores[n, 5 params], predicted column index per row)"""
    X = X.reset_index(drop=True)
    species = np.asarray(species)
    proba = model.predict_proba(X)
    cols = proba.argmax(1)
    base = proba[np.arange(len(X)), cols]
    out = np.zeros((len(X), len(PARAMS)))
    for sp in np.unique(species):
        m = species == sp
        ref = healthy_reference(sp)
        rows = np.where(m)[0]
        for j, p in enumerate(PARAMS):
            Xm = X.iloc[rows].copy()
            for f in GROUPS[p]:
                Xm[f] = ref[f]
            pm = model.predict_proba(Xm)[np.arange(len(rows)), cols[rows]]
            out[rows, j] = base[rows] - pm
    return out, cols


def shap_scores(model, X):
    import shap  # optional dependency
    if id(model) not in _EXPL:
        _EXPL[id(model)] = shap.TreeExplainer(model)
    sv = _EXPL[id(model)].shap_values(X)
    arr = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # older/newer shap formats
    if arr.ndim != 3 or arr.shape[:2] != X.shape:
        raise ValueError(f"unexpected SHAP output shape {arr.shape}")
    cols = model.predict_proba(X).argmax(1)
    chosen = arr[np.arange(len(X)), :, cols]
    feats = list(X.columns)
    out = np.zeros((len(X), len(PARAMS)))
    for j, p in enumerate(PARAMS):
        out[:, j] = chosen[:, [feats.index(f) for f in GROUPS[p]]].sum(1)
    return out, cols


def attribute(model, X, species, method="auto"):
    """Returns (scores, predicted_cols, method_used)."""
    if method in ("auto", "shap"):
        try:
            s, c = shap_scores(model, X)
            return s, c, "SHAP"
        except Exception:
            if method == "shap":
                raise
    s, c = occlusion_scores(model, X, species)
    return s, c, "occlusion"


def trend_word(param, df):
    """'falling' / 'rising' if the parameter moved noticeably over the last hour, else ''."""
    from .monitoring import MIN_STEP
    if len(df) > 6:
        d = df[param].iloc[-1] - df[param].iloc[-7]
        if abs(d) >= MIN_STEP[param]:
            return "falling" if d < 0 else "rising"
    return ""


def driver_text(species, param, df):
    """Plain-language reason for one parameter, e.g. 'dissolved oxygen is low and falling'."""
    from .monitoring import param_status
    v = df[param].iloc[-1]
    name = LABELS[param][0].lower()
    r = SPECIES_THRESHOLDS[species][param]
    status = param_status(species, param, v)
    trend = trend_word(param, df)
    if status == "OK":
        return f"{name} is within range but {trend}" if trend else f"{name} is close to its limit"
    if r["type"] == "low_bad":
        level = "low"
    elif r["type"] == "high_bad":
        level = "high"
    else:
        level = "low" if v < r["ok"][0] else "high"
    return f"{name} is {level}" + (f" and {trend}" if trend else "")


def explain_latest(bundle, df, species, method="auto"):
    """Explain the forecast for the newest reading. Returns None if there is not enough history."""
    if bundle is None or len(df) < 7:
        return None
    X = build_features(df.tail(12).reset_index(drop=True), species).iloc[[-1]]
    if any(c not in X.columns for c in bundle["features"]):
        return None          # model trained for a different species list: retrain
    X = X[bundle["features"]]
    if X.isna().any(axis=None):
        return None
    scores, cols, used = attribute(bundle["model"], X, [species], method)
    target = CLASSES[int(bundle["model"].classes_[cols[0]])]
    sc = {p: float(scores[0, j]) for j, p in enumerate(PARAMS)}
    if target == "OK":
        return {"method": used, "target": target, "scores": sc, "top": None,
                "text": "The model forecasts OK: no parameter is pushing towards a warning."}
    top = max(sc, key=sc.get)
    return {"method": used, "target": target, "scores": sc, "top": top,
            "text": f"Forecast {target} mainly because {driver_text(species, top, df)}."}


# the parameter each simulated incident is built around (ground truth for checking explanations)
EXPECTED = {"low_oxygen": "do", "ammonia_spike": "ammonia", "ph_drift": "ph"}


def evaluate_explanations(model, test, features, shap_sample=400, seed=0):
    """Does the top driver match the injected cause?  Only incident runs, only rows where the
    model forecasts a risk. Reported for Critical forecasts and for Warning-or-worse forecasts."""
    inc = test[test["scenario"].isin(EXPECTED)].reset_index(drop=True)
    X = inc[features]
    pred_cls = model.classes_[model.predict_proba(X).argmax(1)]
    report = {}

    def agreement(scores, mask):
        top = np.array(PARAMS)[scores.argmax(1)]
        exp = inc["scenario"].map(EXPECTED).values
        ok = (top == exp)
        res = {"rows": int(mask.sum()), "top_driver_matches_cause": float(ok[mask].mean()) if mask.any() else None}
        res["by_scenario"] = {s: float(ok[mask & (inc["scenario"].values == s)].mean())
                              for s in EXPECTED if (mask & (inc["scenario"].values == s)).any()}
        return res

    sc, _ = occlusion_scores(model, X, inc["species"].values)
    report["occlusion"] = {"critical_forecasts": agreement(sc, pred_cls == 2),
                           "warning_or_worse_forecasts": agreement(sc, pred_cls >= 1)}
    try:                                     # SHAP only if installed
        import shap  # noqa: F401
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(inc), size=min(shap_sample, len(inc)), replace=False))
        Xs = X.iloc[idx]
        ss, _ = shap_scores(model, Xs)
        sub_inc = inc.iloc[idx].reset_index(drop=True)
        pc = pred_cls[idx]
        top = np.array(PARAMS)[ss.argmax(1)]
        exp = sub_inc["scenario"].map(EXPECTED).values
        m = pc == 2
        report["shap"] = {"critical_forecasts": {"rows": int(m.sum()),
                          "top_driver_matches_cause": float((top == exp)[m].mean()) if m.any() else None},
                          "agrees_with_occlusion": float((top == np.array(PARAMS)[sc[idx].argmax(1)]).mean())}
    except ImportError:
        report["shap"] = None
    return report
