"""Step 4 of the flow: species-specific rules + anomaly detection.
Also holds the rule-based risk labels (used later to train the ML model)
and rule-based recommendations (the agent will call these as a tool)."""
import numpy as np
import pandas as pd
from .thresholds import SPECIES_THRESHOLDS, PARAMS, LABELS

RANK = {"OK": 0, "Warning": 1, "Critical": 2}
NAME = {0: "OK", 1: "Warning", 2: "Critical"}


def param_status(species, param, value):
    r = SPECIES_THRESHOLDS[species][param]
    if r["type"] == "range":
        if r["ok"][0] <= value <= r["ok"][1]:
            return "OK"
        if r["warn"][0] <= value <= r["warn"][1]:
            return "Warning"
        return "Critical"
    if r["type"] == "low_bad":
        if value >= r["ok_min"]:
            return "OK"
        return "Critical" if value < r["crit_below"] else "Warning"
    if value <= r["ok_max"]:  # high_bad
        return "OK"
    return "Critical" if value > r["crit_above"] else "Warning"


def row_statuses(species, row):
    return {p: param_status(species, p, row[p]) for p in PARAMS}


def overall_risk(statuses):
    return NAME[max(RANK[s] for s in statuses.values())]


def label_dataframe(df, species):
    """Rule-based risk label for every row (training labels for phase 3)."""
    out = df.copy()
    for p in PARAMS:
        out[f"{p}_status"] = [param_status(species, p, v) for v in out[p]]
    out["risk"] = [overall_risk({p: r[f"{p}_status"] for p in PARAMS})
                   for _, r in out.iterrows()]
    return out


# a change must also be at least this big in real units, to ignore tiny noisy values
MIN_STEP = {"ph": 0.3, "temperature": 1.5, "do": 0.5, "ammonia": 0.01, "turbidity": 8}


def detect_anomalies(df, window=18, z_thresh=3.0, drop_frac=0.15, lookback=6):
    """Flag sudden changes: (a) rolling z-score, (b) fast fall/rise over `lookback` steps.
    Returns a dict {param: reason} for the LATEST reading."""
    found = {}
    if len(df) < window + 1:
        return found
    for p in PARAMS:
        s = df[p].astype(float)
        hist = s.iloc[-(window + 1):-1]
        sd = hist.std() or 1e-9
        z = (s.iloc[-1] - hist.mean()) / sd
        past = s.iloc[-1 - lookback]
        change = (s.iloc[-1] - past) / (abs(past) + 1e-9)
        big_enough = abs(s.iloc[-1] - past) >= MIN_STEP[p]
        if abs(z) > z_thresh and big_enough:
            found[p] = f"unusual value (z={z:+.1f})"
        elif abs(change) > drop_frac and big_enough:
            found[p] = f"{'fell' if change < 0 else 'rose'} {abs(change)*100:.0f}% in the last hour"
    return found


def main_cause(species, row):
    """Placeholder explanation: the parameter furthest into its danger zone.
    Replaced by SHAP in phase 4."""
    sev = {}
    for p in PARAMS:
        s = param_status(species, p, row[p])
        sev[p] = RANK[s]
    worst = max(sev, key=lambda p: (sev[p], p == "do"))
    return worst if sev[worst] > 0 else None


def recommend(species, row, anomalies=None):
    """Rule-based actions (from the plan). Returns (list of steps, short reason).
    Steps are merged (no duplicate feeding advice), ordered by the worst problem first, and the final
    re-check names every flagged parameter."""
    st = row_statuses(species, row)
    flagged = [p for p in PARAMS if st[p] != "OK"]
    if not flagged:
        return ["No action needed. Keep monitoring."], "all readings are in the safe range"
    do_bad, nh3_bad, turb_bad = st["do"] != "OK", st["ammonia"] != "OK", st["turbidity"] != "OK"
    ph_temp_bad = st["ph"] != "OK" or st["temperature"] != "OK"

    reasons = []
    if do_bad:
        reasons.append("dissolved oxygen is low")
    if nh3_bad:
        reasons.append("ammonia is high")
    if turb_bad:
        reasons.append("turbidity is out of range")
    if ph_temp_bad:
        reasons.append("pH or temperature is out of range")

    air = ["Switch on the aerator now."] if do_bad else []
    feed = []
    if do_bad:
        feed = ["Stop feeding for the next 6 hours."]
    elif nh3_bad:
        feed = ["Stop or reduce feeding."]
    water = []
    if nh3_bad:
        water = ["Change part of the water (about 20–30%)" + (" and check for algae or mud." if turb_bad else ".")]
    elif turb_bad:
        water = ["Change part of the water and check for algae or mud."]
    inspect = []
    if len(flagged) >= 2:
        inspect = ["Several readings are off together: inspect the fish for disease or stress."]
    elif ph_temp_bad:
        inspect = ["Check the pond for stress signs: fish at the surface, gasping, lazy."]

    if do_bad and nh3_bad:
        recheck = "Re-check oxygen and ammonia in 1 hour; if still not safe, change part of the water."
    elif do_bad:
        recheck = "Re-check oxygen in 1 hour; if still low, change part of the water."
    elif nh3_bad:
        recheck = "Re-check ammonia in 1 hour; if still high, change more water."
    else:
        recheck = "Re-check all readings in 1 hour."

    ammonia_worse = RANK[st["ammonia"]] > RANK[st["do"]]      # the worst problem's actions come first
    steps = (feed + water + air if ammonia_worse else air + feed + water) + inspect + [recheck]
    return steps, "; ".join(reasons)
