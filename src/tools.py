"""The agent's six tools. Each takes a pond id and returns plain JSON-serialisable data."""
import pandas as pd

from . import db, explain, notify, rag
from . import model as risk_model
from .monitoring import row_statuses, overall_risk, detect_anomalies, recommend
from .thresholds import PARAMS, LABELS

CH_TELEGRAM = "Telegram"
CH_SIM = "Simulated (Telegram not configured)"
CH_FAIL = "Simulated (Telegram failed)"
AGENT_CHANNELS = {CH_TELEGRAM, CH_SIM, CH_FAIL}

PARAM_SOURCE = {"do": "low_oxygen", "ammonia": "ammonia", "ph": "ph_temperature_turbidity",
                "temperature": "ph_temperature_turbidity", "turbidity": "ph_temperature_turbidity"}

TOOL_SPECS = [
    ("get_latest_readings", "Current pH, temperature, oxygen, ammonia and turbidity with species-specific status"),
    ("detect_anomaly", "Flags sudden changes such as a fast oxygen drop"),
    ("predict_risk", "Random Forest forecast of the pond's risk 30 minutes ahead"),
    ("explain_prediction", "Which parameter drives the forecast (SHAP or occlusion)"),
    ("get_recommendation", "Rule-based actions plus retrieved guideline passages (RAG)"),
    ("send_alert", "Sends the message to the farmer (Telegram, or logged if Telegram is not set up)"),
]


def fmt_value(param, v):
    return f"{v:.3f}" if param == "ammonia" else (f"{v:.0f}" if param == "turbidity" else f"{v:.1f}")


class Toolbox:
    def __init__(self, con, bundle=None):
        self.con, self.bundle = con, bundle
        self._df = {}

    # helpers ------------------------------------------------------------
    def pond(self, pond_id):
        ponds = db.get_ponds(self.con)
        row = ponds[ponds["id"] == pond_id]
        if row.empty:
            raise ValueError(f"unknown pond id {pond_id}")
        return row.iloc[0]

    def df(self, pond_id):
        if pond_id not in self._df:
            self._df[pond_id] = db.get_readings(self.con, pond_id, limit=400)
        return self._df[pond_id]

    # tools --------------------------------------------------------------
    def get_latest_readings(self, pond_id):
        p, df = self.pond(pond_id), self.df(pond_id)
        if df.empty:
            return {"available": False, "reason": "no readings for this pond"}
        last = df.iloc[-1]
        st = row_statuses(p["species"], last)
        return {"available": True, "pond": p["name"], "species": p["species"], "timestamp": str(last["ts"]),
                "readings": {q: {"label": LABELS[q][0], "unit": LABELS[q][1], "value": float(last[q]),
                                 "status": st[q], "trend": explain.trend_word(q, df)} for q in PARAMS},
                "risk_now": overall_risk(st)}

    def detect_anomaly(self, pond_id):
        return {"anomalies": detect_anomalies(self.df(pond_id))}

    def predict_risk(self, pond_id):
        fc = risk_model.predict_latest(self.bundle, self.df(pond_id), self.pond(pond_id)["species"])
        if fc is None:
            return {"available": False, "reason": "no trained model for this species, or not enough history"}
        cls, probs = fc
        return {"available": True, "forecast": cls, "confidence": float(probs[cls]),
                "minutes_ahead": self.bundle["horizon_min"], "probabilities": probs}

    def explain_prediction(self, pond_id):
        e = explain.explain_latest(self.bundle, self.df(pond_id), self.pond(pond_id)["species"])
        if e is None:
            return {"available": False}
        return {"available": True, **e}

    def get_recommendation(self, pond_id):
        p, df = self.pond(pond_id), self.df(pond_id)
        last = df.iloc[-1]
        steps, reason = recommend(p["species"], last, detect_anomalies(df))
        st = row_statuses(p["species"], last)
        bad = [f"{LABELS[q][0]} {s}" for q, s in st.items() if s != "OK"]
        query = " ".join(bad + [reason] + steps + [p["species"]]) if bad else f"routine monitoring {p['species']}"
        passages = rag.retrieve(query, k=6)
        bad_params = [q for q, v in st.items() if v != "OK"]
        if bad_params:        # keep only guidance about what is actually wrong (plus species notes)
            allowed = {PARAM_SOURCE[q] for q in bad_params} | {"species_notes"}
            passages = [g for g in passages if g["source"] in allowed]
        return {"steps": steps, "reason": reason,
                "guidelines": [{"source": g["source"], "text": g["text"]} for g in passages[:3]]}

    def send_alert(self, pond_id, level, text, dry_run=False):
        if dry_run:
            return {"sent": False, "channel": "dry run", "error": None}
        channel, error = CH_SIM, None
        if notify.telegram_configured():
            try:
                notify.send_telegram(text)
                channel = CH_TELEGRAM
            except notify.NotifyError as e:
                channel, error = CH_FAIL, str(e)
        db.log_alert(self.con, pond_id, level, channel, text)
        return {"sent": channel == CH_TELEGRAM, "channel": channel, "error": error}
