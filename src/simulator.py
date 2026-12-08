"""Pond data simulator: daily cycles, noise, and injected incidents.

Scenarios
  normal         healthy pond
  low_oxygen     DO falls while temperature rises (matches the plan's example)
  ammonia_spike  ammonia builds up, DO slightly low
  ph_drift       pH drifts upward (algal bloom)
"""
import numpy as np
import pandas as pd

# pond-to-pond baseline offsets: temperature and pH vary much less between ponds than DO/ammonia/turbidity
JITTER_SCALE = {"temperature": 0.33, "ph": 0.33}

SCENARIOS = ["normal", "low_oxygen", "ammonia_spike", "ph_drift"]

# Typical healthy centre values per species
BASE = {
    "Common carp": dict(ph=7.6, temperature=27.0, do=5.8, ammonia=0.012, turbidity=40),
    "Catla":   dict(ph=7.6, temperature=29.0, do=6.8, ammonia=0.008, turbidity=26),
    "Murrel":  dict(ph=7.5, temperature=30.0, do=5.0, ammonia=0.020, turbidity=35),
}


def apply_incident(scenario, severity, ramp, b, do, temp, ph, amm, turb):
    """Shift the five parameters for an incident. `ramp` runs 0 -> 1 (scalar for the live stream, array for history)."""
    if scenario == "low_oxygen":
        # steer DO towards a crisis value, not just subtract: the natural daily cycle
        # would otherwise hide the incident
        do = do * (1 - ramp) + (b["do"] * (1 - 0.58 * severity)) * ramp
        temp = temp + 1.5 * severity * ramp
        amm = amm + 0.010 * severity * ramp
    elif scenario == "ammonia_spike":
        amm = amm * (1 - ramp) + 0.13 * severity * ramp
        do = do - 1.2 * severity * ramp
        turb = turb + 15 * severity * ramp
    elif scenario == "ph_drift":
        ph = ph + 1.4 * severity * ramp
        do = do + 1.0 * severity * ramp
    elif scenario != "normal":
        raise ValueError(f"unknown scenario {scenario}")
    return do, temp, ph, amm, turb


def generate(species="Catla", hours=24, step_min=10, scenario="normal",
             end=None, seed=None, severity=1.0, onset=0.6, jitter=0.0):
    """Return a DataFrame of readings ending at `end` (default: now).
    severity: scales how bad the incident gets (1.0 = default demo incident)
    onset:    fraction of the window at which the incident starts (0.6 = default)
    jitter:   pond-to-pond variation of the healthy baseline (0 = none)"""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now().floor("min") if end is None else pd.Timestamp(end)
    n = int(hours * 60 / step_min)
    ts = pd.date_range(end=end, periods=n, freq=f"{step_min}min")
    b = dict(BASE[species])
    if jitter:
        b = {k: v * (1 + rng.normal(0, jitter * JITTER_SCALE.get(k, 1.0))) for k, v in b.items()}
    hod = ts.hour + ts.minute / 60
    t = np.arange(n) / max(n - 1, 1)          # 0 -> 1 across the window

    # daily cycles: temperature peaks ~15:00, oxygen peaks late afternoon, lowest before dawn
    temp = b["temperature"] + 1.8 * np.sin((hod - 9) / 24 * 2 * np.pi) + rng.normal(0, .15, n)
    do = b["do"] + 1.3 * np.sin((hod - 10) / 24 * 2 * np.pi) + rng.normal(0, .12, n)
    ph = b["ph"] + 0.25 * np.sin((hod - 10) / 24 * 2 * np.pi) + rng.normal(0, .03, n)
    amm = b["ammonia"] + rng.normal(0, .0015, n)
    turb = b["turbidity"] + rng.normal(0, 1.2, n)

    ramp = np.clip((t - onset) / (1 - onset), 0, 1) ** 1.5   # incident accelerates towards the end
    do, temp, ph, amm, turb = apply_incident(scenario, severity, ramp, b, do, temp, ph, amm, turb)

    df = pd.DataFrame(dict(ts=ts, ph=ph, temperature=temp, do=np.clip(do, 0.3, None),
                           ammonia=np.clip(amm, 0, None), turbidity=np.clip(turb, 0, None)))
    return df.round({"ph": 2, "temperature": 1, "do": 2, "ammonia": 3, "turbidity": 0})


def inject_faults(df, rate=0.01, seed=None):
    """Add missing values and impossible readings (e.g. pH 50) to test the cleaning step."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    for col in ["ph", "temperature", "do", "ammonia", "turbidity"]:
        m = rng.random(len(df)) < rate
        df.loc[m, col] = np.nan
    bad = rng.random(len(df)) < rate
    df.loc[bad, "ph"] = 50
    return df


PARAM_NAMES = ["ph", "temperature", "do", "ammonia", "turbidity"]
_NOISE = {"ph": 0.03, "temperature": 0.15, "do": 0.12, "ammonia": 0.0015, "turbidity": 1.2}


class PondStream:
    """Produces ONE new reading per call to next(), continuing from the pond's last values.

    Follows the same daily cycle and incident physics as generate(), smoothed (AR(1)) so it continues
    seamlessly from wherever the history ended. An incident ramps up, holds, then recovers
    (the farmer fixes it), or can be ended early with end_incident()."""

    def __init__(self, species, last_values, last_ts, seed=None, step_min=10,
                 ramp_steps=30, hold_steps=12, recover_steps=24, alpha=0.35):
        self.species, self.b = species, dict(BASE[species])
        self.smooth = {p: float(last_values[p]) for p in PARAM_NAMES}
        self.ts, self.step_min = pd.Timestamp(last_ts), step_min
        self.rng = np.random.default_rng(seed)
        self.ramp_steps, self.hold_steps, self.recover_steps, self.alpha = ramp_steps, hold_steps, recover_steps, alpha
        self.scenario, self.severity, self.phase, self.k, self.r, self.r0 = "normal", 1.0, "off", 0, 0.0, 0.0

    @property
    def active(self):
        return self.phase != "off"

    def start_incident(self, scenario, severity=1.0):
        if scenario not in SCENARIOS or scenario == "normal":
            raise ValueError(f"unknown incident {scenario}")
        self.scenario, self.severity, self.phase, self.k, self.r = scenario, float(severity), "ramp", 0, 0.0

    def end_incident(self):
        """The farmer acts: start recovering from the current level."""
        if self.active and self.phase != "recover":
            self.phase, self.k, self.r0 = "recover", 0, self.r

    def _advance(self):
        if self.phase == "ramp":
            self.k += 1
            self.r = min(1.0, self.k / self.ramp_steps) ** 1.5
            if self.k >= self.ramp_steps:
                self.phase, self.k = "hold", 0
        elif self.phase == "hold":
            self.k += 1
            self.r = 1.0
            if self.k >= self.hold_steps:
                self.phase, self.k, self.r0 = "recover", 0, 1.0
        elif self.phase == "recover":
            self.k += 1
            self.r = max(0.0, self.r0 * (1 - self.k / self.recover_steps))
            if self.k >= self.recover_steps:
                self.phase, self.scenario, self.r = "off", "normal", 0.0

    def next(self):
        self._advance()
        self.ts = self.ts + pd.Timedelta(minutes=self.step_min)
        hod = self.ts.hour + self.ts.minute / 60
        b = self.b
        temp = b["temperature"] + 1.8 * np.sin((hod - 9) / 24 * 2 * np.pi)
        do = b["do"] + 1.3 * np.sin((hod - 10) / 24 * 2 * np.pi)
        ph = b["ph"] + 0.25 * np.sin((hod - 10) / 24 * 2 * np.pi)
        do, temp, ph, amm, turb = apply_incident(self.scenario, self.severity, self.r, b, do, temp, ph,
                                                 b["ammonia"], b["turbidity"])
        target = {"ph": ph, "temperature": temp, "do": do, "ammonia": amm, "turbidity": turb}
        row = {}
        for p in PARAM_NAMES:
            self.smooth[p] += self.alpha * (target[p] - self.smooth[p])
            row[p] = self.smooth[p] + self.rng.normal(0, _NOISE[p])
        row["do"] = max(row["do"], 0.3)
        row["ammonia"], row["turbidity"] = max(row["ammonia"], 0.0), max(row["turbidity"], 0.0)
        return {"ts": self.ts, "ph": round(row["ph"], 2), "temperature": round(row["temperature"], 1),
                "do": round(row["do"], 2), "ammonia": round(row["ammonia"], 3), "turbidity": round(row["turbidity"])}
