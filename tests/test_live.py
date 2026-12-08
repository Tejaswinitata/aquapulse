import json, os, tempfile
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import agent, config, db, llm, simulator
from src.dataset import make_runs, runs_to_frame, feature_columns
from src.live import LiveRunner
from src.monitoring import overall_risk, row_statuses
from src.simulator import PondStream
from src.tools import Toolbox

_frame = runs_to_frame(make_runs(n_per_combo=8, seed=3))
_feats = feature_columns(_frame)
BUNDLE = {"model": RandomForestClassifier(n_estimators=40, min_samples_leaf=3, random_state=0, n_jobs=-1)
          .fit(_frame[_feats], _frame["risk_next"]), "features": _feats, "horizon_min": 30}

GOLDEN = {"Catla|low_oxygen": {"ph": 1094.69, "temperature": 4211.4, "do": 891.71, "ammonia": 1.395, "turbidity": 3755.0}, "Murrel|ammonia_spike": {"ph": 1080.04, "temperature": 4320.4, "do": 689.66, "ammonia": 5.426, "turbidity": 5383.0}, "Common carp|ph_drift": {"ph": 1108.95, "temperature": 3817.8, "do": 846.18, "ammonia": 1.75, "turbidity": 6033.0}, "Catla|normal": {"ph": 1094.37, "temperature": 4174.1, "do": 976.77, "ammonia": 1.178, "turbidity": 3702.0}}


def fresh():
    import importlib
    importlib.reload(llm)
    agent._BLOCK["until"] = None
    for k in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_BASE_URL",
              "MAX_LLM_CALLS_PER_DAY", "HOLD_MIN", "LLM_BACKOFF_MIN", "ALERT_COOLDOWN_MIN"):
        os.environ.pop(k, None)
    config.ENV_PATH = type(config.ENV_PATH)(tempfile.mkdtemp()) / "none.env"


def new_db(names=(("Pond 1", "Catla"), ("Pond 2", "Common carp"), ("Pond 3", "Murrel"))):
    con = db.connect(os.path.join(tempfile.mkdtemp(), "t.db"))
    for i, (n, sp) in enumerate(names):
        pid = db.add_pond(con, n, sp)
        db.insert_readings(con, pid, simulator.generate(sp, 24, 10, "normal", seed=i, end="2026-12-07 06:00"))
    return con


def smart(system, user):
    acts = json.loads(user)["approved_actions"]
    return {"alert": True, "why": "Oxygen is falling fast, which can stress the fish.", "reason": "r",
            "steps": [{"action": a["id"], "text": a["action"]} for a in acts]}


def test_generate_is_unchanged_by_the_refactor():
    for key, sums in GOLDEN.items():
        sp, sc = key.split("|")
        sd, sev = {"Catla|low_oxygen": (3, 1.0), "Murrel|ammonia_spike": (2, 1.0), "Common carp|ph_drift": (5, 0.8), "Catla|normal": (1, 1.0)}[key]
        df = simulator.generate(sp, 24, 10, sc, end="2026-01-01 12:00", seed=sd, severity=sev, jitter=0.04 if sc == "ph_drift" else 0)
        assert {c: round(float(df[c].sum()), 3) for c in sums} == sums, key


def test_stream_continues_the_history_and_a_healthy_pond_stays_healthy():
    h = simulator.generate("Catla", 24, 10, "normal", end="2026-12-07 03:00", seed=1)
    st = PondStream("Catla", h.iloc[-1], h.iloc[-1]["ts"], seed=1)
    rows = [st.next() for _ in range(200)]
    assert abs(rows[0]["do"] - h.iloc[-1]["do"]) < 1.0 and abs(rows[0]["temperature"] - h.iloc[-1]["temperature"]) < 1.5
    assert rows[0]["ts"] == h.iloc[-1]["ts"] + pd.Timedelta(minutes=10) and rows[1]["ts"] - rows[0]["ts"] == pd.Timedelta(minutes=10)
    risks = [overall_risk(row_statuses("Catla", pd.Series(r))) for r in rows]
    assert risks.count("Critical") == 0 and risks.count("Warning") / len(risks) < 0.03
    again = PondStream("Catla", h.iloc[-1], h.iloc[-1]["ts"], seed=1)
    assert [again.next()["do"] for _ in range(5)] == [r["do"] for r in rows[:5]]          # deterministic


def test_stream_incident_ramps_up_then_recovers_and_can_be_ended_early():
    h = simulator.generate("Catla", 24, 10, "normal", end="2026-12-07 03:00", seed=1)
    st = PondStream("Catla", h.iloc[-1], h.iloc[-1]["ts"], seed=1, ramp_steps=10, hold_steps=4, recover_steps=10)
    for _ in range(5):
        st.next()
    st.start_incident("low_oxygen", 1.25)
    risks = [overall_risk(row_statuses("Catla", pd.Series(st.next()))) for _ in range(50)]
    assert risks.index("Warning") < risks.index("Critical") and set(risks[-10:]) == {"OK"} and not st.active
    # the farmer acts mid-ramp: the level only goes down from there
    st.start_incident("ammonia_spike", 1.0)
    for _ in range(5):
        st.next()
    peak = st.r
    st.end_incident()
    levels = []
    for _ in range(12):
        st.next()
        levels.append(st.r)
    assert all(b <= a + 1e-9 for a, b in zip([peak] + levels, levels)) and levels[-1] == 0 and not st.active
    try:
        st.start_incident("normal"); assert False
    except ValueError:
        pass


def test_db_incident_queue_state_and_limited_reads():
    fresh(); con = new_db()
    last5 = db.get_readings(con, 1, limit=5)
    assert len(last5) == 5 and last5["ts"].is_monotonic_increasing and last5["ts"].iloc[-1] == db.get_readings(con, 1)["ts"].iloc[-1]
    db.add_incident(con, 1, "low_oxygen", 1.2); db.add_incident(con, 2, "clear")
    assert [(i["pond_id"], i["scenario"]) for i in db.pop_pending_incidents(con)] == [(1, "low_oxygen"), (2, "clear")]
    assert db.pop_pending_incidents(con) == []
    db.set_state(con, "k", 1); db.set_state(con, "k", 2)
    assert db.get_state(con, "k") == "2" and db.get_state(con, "missing", "d") == "d"


def test_watch_mode_end_to_end_alert_escalation_recovery_and_quiet_ponds():
    fresh(); con = new_db(); os.environ["GROQ_API_KEY"] = "x"; calls = []
    def fake(system, user, **kw):
        calls.append(json.loads(user)["pond"])
        return smart(system, user)
    llm.chat_json = fake
    runner = LiveRunner(con, BUNDLE, schedule={3: [(0, "low_oxygen", 1.25)]},
                        stream_kwargs=dict(ramp_steps=8, hold_steps=4, recover_steps=8))
    for _ in range(70):
        runner.tick()
    assert all(len(db.get_readings(con, pid)) == 144 + 70 for pid in (1, 2, 3))
    levels = [r.level for r in db.get_alerts(con, 1, 50).iloc[::-1].itertuples()]               # oldest first
    assert levels == ["Warning", "Critical", "Recovered"] or levels == ["Critical", "Recovered"], levels
    assert db.get_alerts(con, 2, 10).empty and db.get_alerts(con, 3, 10).empty                  # healthy ponds stay silent
    assert set(calls) == {"Pond 1"} and len(calls) <= 2                                         # LLM only for the incident
    runs = pd.read_sql("SELECT action FROM agent_runs", con)["action"]
    assert not runs.isin(["monitor", "alert_suppressed", "no_alert_recent"]).any()              # compact log
    assert db.get_state(con, "stream_tick") == "70" and db.get_state(con, "stream_heartbeat")


def test_incident_from_the_dashboard_queue_is_picked_up():
    fresh(); con = new_db(); runner = LiveRunner(con, BUNDLE, use_llm=False, send=False,
                                                stream_kwargs=dict(ramp_steps=6, hold_steps=3, recover_steps=6))
    runner.tick()
    db.add_incident(con, 2, "ammonia_spike", 1.2)
    seen = set()
    for _ in range(14):
        seen |= {r["level"] for r in runner.tick() if r["pond_id"] == 2}
    assert "Critical" in seen or "Warning" in seen


def test_hold_memory_stops_repeated_llm_questions_about_the_same_warning():
    fresh(); con = new_db(); os.environ["GROQ_API_KEY"] = "x"; calls = []
    original = Toolbox.predict_risk
    Toolbox.predict_risk = lambda self, pid: {"available": True, "forecast": "Warning", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
    def fake(system, user, **kw):
        calls.append(1)
        return {"alert": False, "why": "Minor dip, watching it.", "steps": [], "reason": "minor"}
    llm.chat_json = fake
    try:
        a = agent.run_agent(con, 2, BUNDLE, log="events")
        b = agent.run_agent(con, 2, BUNDLE, log="events")
        c = agent.run_agent(con, 2, BUNDLE, log="events", now=pd.Timestamp.now() + pd.Timedelta(minutes=20))
    finally:
        Toolbox.predict_risk = original
    assert a["action"] == "no_alert" and b["action"] == "no_alert_recent" and c["action"] == "no_alert" and len(calls) == 2


def test_daily_budget_and_backoff_protect_the_api_key():
    fresh(); con = new_db(); os.environ.update(GROQ_API_KEY="x", MAX_LLM_CALLS_PER_DAY="1"); calls = []
    def fake(system, user, **kw):
        calls.append(1)
        return smart(system, user)
    llm.chat_json = fake
    first = agent.run_agent(con, 1, BUNDLE, force=True)          # Pond 1 is healthy here: force a Warning via the forecast
    assert first["action"] == "monitor"
    original = Toolbox.predict_risk
    Toolbox.predict_risk = lambda self, pid: {"available": True, "forecast": "Critical", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
    try:
        one = agent.run_agent(con, 1, BUNDLE, force=True)
        two = agent.run_agent(con, 1, BUNDLE, force=True)
    finally:
        Toolbox.predict_risk = original
    assert one["used_llm"] and not two["used_llm"] and "budget" in two["llm_error"] and two["action"] == "alert_sent" and len(calls) == 1
    # back-off after an error: no new API calls for a few minutes, then it tries again
    fresh(); con = new_db(); os.environ["GROQ_API_KEY"] = "x"; calls.clear()
    def broken(system, user, **kw):
        calls.append(1)
        raise llm.LLMError("HTTP 500")
    llm.chat_json = broken
    Toolbox.predict_risk = lambda self, pid: {"available": True, "forecast": "Critical", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
    try:
        agent.run_agent(con, 1, BUNDLE, force=True)
        again = agent.run_agent(con, 1, BUNDLE, force=True)
        later = agent.run_agent(con, 1, BUNDLE, force=True, now=pd.Timestamp.now() + pd.Timedelta(minutes=6))
    finally:
        Toolbox.predict_risk = original
    assert len(calls) == 2 and "paused" in again["llm_error"] and later["llm_error"] == "HTTP 500"


def test_recovery_notice_needs_a_prior_alert_and_a_stable_hour_and_never_repeats():
    fresh(); con = new_db()
    assert agent.run_agent(con, 1, BUNDLE, use_llm=False)["action"] == "monitor"                # never alerted: no notice
    db.log_alert(con, 1, "Critical", "Simulated (Telegram not configured)", "x")
    assert agent.run_agent(con, 1, BUNDLE, use_llm=False, send=False)["action"] == "monitor"    # dry run: nothing sent
    r = agent.run_agent(con, 1, BUNDLE, use_llm=False)
    assert r["action"] == "recovered" and "RECOVERED" in r["message"] and "Pond 1" in r["message"]
    assert agent.run_agent(con, 1, BUNDLE, use_llm=False)["action"] == "monitor"                # only once
    assert db.get_alerts(con, 1, 5).iloc[0]["level"] == "Recovered"


def test_headline_follows_the_models_driver_when_two_parameters_are_equally_bad():
    fresh(); con = db.connect(os.path.join(tempfile.mkdtemp(), "t.db"))
    pid = db.add_pond(con, "Pond 3", "Murrel")
    h = simulator.generate("Murrel", 24, 10, "normal", seed=2, end="2026-12-07 12:00")
    h.loc[h.index[-1], ["do", "ammonia"]] = [2.5, 0.08]            # both Warning for a murrel
    db.insert_readings(con, pid, h)
    originals = (Toolbox.predict_risk, Toolbox.explain_prediction)
    Toolbox.predict_risk = lambda self, p: {"available": True, "forecast": "Critical", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
    try:
        for driver, word in (("ammonia", "ammonia"), ("do", "dissolved oxygen")):
            Toolbox.explain_prediction = lambda self, p, d=driver: {"available": True, "method": "t", "target": "Critical", "scores": {}, "top": d, "text": "t"}
            r = agent.run_agent(con, pid, BUNDLE, use_llm=False, force=True)
            assert word in r["message"].splitlines()[0].lower(), r["message"]
    finally:
        Toolbox.predict_risk, Toolbox.explain_prediction = originals


def test_headline_says_expected_when_the_pond_is_not_at_that_level_yet():
    fresh(); con = db.connect(os.path.join(tempfile.mkdtemp(), "t.db"))
    pid = db.add_pond(con, "Pond 3", "Murrel")
    h = simulator.generate("Murrel", 24, 10, "normal", seed=2, end="2026-12-07 12:00")
    h.loc[h.index[-1], "ammonia"] = 0.08                        # Warning now (critical limit is 0.12)
    db.insert_readings(con, pid, h)
    original = Toolbox.predict_risk
    try:
        Toolbox.predict_risk = lambda self, p: {"available": True, "forecast": "Critical", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
        early = agent.run_agent(con, pid, BUNDLE, use_llm=False, force=True)
        Toolbox.predict_risk = lambda self, p: {"available": True, "forecast": "Warning", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
        now = agent.run_agent(con, pid, BUNDLE, use_llm=False, force=True)
    finally:
        Toolbox.predict_risk = original
    assert early["message"].splitlines()[0].endswith("CRITICAL expected within 30 min: high ammonia")
    assert now["message"].splitlines()[0].endswith("WARNING: high ammonia")
