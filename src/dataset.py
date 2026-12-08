"""Phase 3: build a labelled training set from simulator runs.

Each row = one moment in one pond. Features use only the PAST (current values, trends,
margins to the species limits). Two labels, both from the species rules:
  risk_now   : rule-based risk at this moment
  risk_next  : rule-based risk HORIZON steps (30 min) later  <- what the model forecasts
Rows are tagged with run_id so train/test can be split BY RUN (no leakage between
neighbouring, almost identical readings).
"""
import numpy as np
import pandas as pd

from . import simulator
from .monitoring import label_dataframe
from .thresholds import SPECIES, SPECIES_THRESHOLDS, PARAMS

HORIZON = 3            # steps of 10 min -> 30 minutes ahead
STEP_MIN = 10
CLASSES = ["OK", "Warning", "Critical"]
CODE = {c: i for i, c in enumerate(CLASSES)}

# typical sensor noise (std) used only in the robustness test
SENSOR_NOISE = {"ph": 0.10, "temperature": 0.4, "do": 0.30, "ammonia": 0.004, "turbidity": 3.0}


def _range_margin(x, lo, hi):
    return np.minimum(x - lo, hi - x)


def build_features(df, species):
    """Features for every row of `df` (needs the previous 6 rows for trends)."""
    t = SPECIES_THRESHOLDS[species]
    f = pd.DataFrame(index=df.index)
    for p in PARAMS:
        f[p] = df[p]
    for p in PARAMS:
        f[f"{p}_d6"] = df[p].diff(6)                 # change over the last hour
    for p in ["do", "ammonia", "temperature"]:
        f[f"{p}_d3"] = df[p].diff(3)                 # change over the last 30 min
    f["do_std6"] = df["do"].rolling(6).std()
    # species-normalised distance to the limits (positive = inside the safe side)
    f["do_margin"] = df["do"] - t["do"]["ok_min"]
    f["do_crit_margin"] = df["do"] - t["do"]["crit_below"]
    f["ammonia_margin"] = t["ammonia"]["ok_max"] - df["ammonia"]
    f["ammonia_crit_margin"] = t["ammonia"]["crit_above"] - df["ammonia"]
    f["ph_margin"] = _range_margin(df["ph"], *t["ph"]["ok"])
    f["temp_margin"] = _range_margin(df["temperature"], *t["temperature"]["ok"])
    f["turb_margin"] = _range_margin(df["turbidity"], *t["turbidity"]["ok"])
    for s in SPECIES:
        f[f"sp_{s}"] = int(species == s)
    return f


def make_runs(n_per_combo=40, hours=24, seed=123):
    """Simulate many independent runs (species x scenario x random severity/onset/time of day)."""
    rng = np.random.default_rng(seed)
    runs, run_id = [], 0
    for species in SPECIES:
        for scenario in simulator.SCENARIOS:
            for _ in range(n_per_combo):
                end = pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=int(rng.integers(0, 24 * 60)))
                raw = simulator.generate(species, hours, STEP_MIN, scenario, end=end,
                                         seed=int(rng.integers(1 << 30)),
                                         severity=float(rng.uniform(0.6, 1.3)),
                                         onset=float(rng.uniform(0.35, 0.8)),
                                         jitter=0.06)
                runs.append(dict(run_id=run_id, species=species, scenario=scenario, raw=raw))
                run_id += 1
    return runs


def runs_to_frame(runs, noise_level=0.0, seed=7):
    """Labels come from the CLEAN readings; features from readings with optional sensor noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for r in runs:
        clean = r["raw"].reset_index(drop=True)
        lab = label_dataframe(clean, r["species"])
        noisy = clean.copy()
        if noise_level:
            for p in PARAMS:
                noisy[p] = noisy[p] + rng.normal(0, SENSOR_NOISE[p] * noise_level, len(noisy))
            noisy["ph"] = noisy["ph"].clip(0, 14)
            for p in ["do", "ammonia", "turbidity"]:
                noisy[p] = noisy[p].clip(lower=0)
        feats = build_features(noisy, r["species"])
        now = lab["risk"].map(CODE)
        feats["risk_now"] = now.values
        feats["risk_next"] = now.shift(-HORIZON).values
        feats["run_id"] = r["run_id"]
        feats["species"] = r["species"]
        feats["scenario"] = r["scenario"]
        feats["ts"] = clean["ts"].values
        parts.append(feats)
    out = pd.concat(parts, ignore_index=True).dropna()
    out["risk_now"] = out["risk_now"].astype(int)
    out["risk_next"] = out["risk_next"].astype(int)
    return out


META = ["risk_now", "risk_next", "run_id", "species", "scenario", "ts"]


def feature_columns(frame):
    return [c for c in frame.columns if c not in META]
