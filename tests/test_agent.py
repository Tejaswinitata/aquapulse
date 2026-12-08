import json, os, sys, tempfile, threading, types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import agent, config, db, llm, notify, rag, simulator
from src.dataset import make_runs, runs_to_frame, feature_columns
from src.tools import Toolbox

_frame = runs_to_frame(make_runs(n_per_combo=8, seed=3))
_feats = feature_columns(_frame)
BUNDLE = {"model": RandomForestClassifier(n_estimators=40, min_samples_leaf=3, random_state=0, n_jobs=-1)
          .fit(_frame[_feats], _frame["risk_next"]), "features": _feats, "horizon_min": 30}


def make_db():
    con = db.connect(os.path.join(tempfile.mkdtemp(), "t.db"))
    for i, (name, sp, sc) in enumerate([("Pond 1", "Catla", "low_oxygen"), ("Pond 2", "Catla", "normal")]):
        pid = db.add_pond(con, name, sp)
        db.insert_readings(con, pid, simulator.generate(sp, 24, 10, sc, seed=i))
    return con


def no_env(monkey=None):
    import importlib
    importlib.reload(llm)          # undo any LLM function a previous test replaced
    agent._BLOCK["until"] = None   # undo any back-off a previous test triggered
    os.environ.pop("MAX_LLM_CALLS_PER_DAY", None)
    for k in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_BASE_URL", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_BASE_URL"):
        os.environ.pop(k, None)
    config.ENV_PATH = type(config.ENV_PATH)(tempfile.mkdtemp()) / "none.env"      # no real .env during tests


GOOD = {"alert": True, "why": "Oxygen is dropping fast because of the heat.", "steps": ["Switch on the aerator.", "Stop feeding today."], "reason": "critical"}


def with_llm(reply, calls):
    def fake(system, user, **kw):
        calls.append(user)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(system, user)
        return reply
    return fake


def smart_reply(system, user):
    """An LLM that obeys the contract: every approved action once, reversed order, same wording."""
    acts = json.loads(user)["approved_actions"]
    return {"alert": True, "why": "Oxygen is dropping fast because of the heat.", "reason": "r",
            "steps": [{"action": a["id"], "text": a["action"]} for a in reversed(acts)]}


def test_healthy_pond_costs_no_llm_call_and_sends_nothing():
    no_env(); con = make_db(); os.environ["GROQ_API_KEY"] = "x"; calls = []
    llm.chat_json = with_llm(GOOD, calls)
    r = agent.run_agent(con, 2, BUNDLE)
    assert r["level"] == "OK" and r["action"] == "monitor" and calls == [] and db.get_alerts(con, 2).empty


def test_critical_pond_uses_llm_text_and_logs_alert():
    no_env(); con = make_db(); os.environ["GROQ_API_KEY"] = "x"; calls = []
    llm.chat_json = with_llm(smart_reply, calls)
    r = agent.run_agent(con, 1, BUNDLE)
    approved = agent._pick_steps(r["facts"]["rule_steps"])
    assert r["level"] == "Critical" and r["used_llm"] and len(calls) == 1
    assert "Oxygen is dropping fast" in r["message"] and all(a in r["message"] for a in approved)
    assert f"1. {approved[-1]}" in r["message"]                       # the LLM's ordering is respected
    assert r["action"] == "alert_sent" and r["channel"].startswith("Simulated")
    assert len(db.get_alerts(con, 1)) == 1 and not db.get_agent_runs(con, 1).empty
    assert "Pond 1" in calls[0] and "guidelines" in calls[0] and "approved_actions" in calls[0] and "rule_steps" not in calls[0]


def test_llm_failure_falls_back_to_rules_and_still_alerts():
    no_env(); con = make_db(); os.environ["GROQ_API_KEY"] = "x"
    llm.chat_json = with_llm(llm.LLMError("HTTP 429: rate limit"), [])
    r = agent.run_agent(con, 1, BUNDLE)
    assert not r["used_llm"] and "429" in r["llm_error"] and r["action"] == "alert_sent"
    assert "aerator" in r["message"].lower()


def test_no_key_falls_back():
    no_env(); con = make_db()
    r = agent.run_agent(con, 1, BUNDLE)
    assert not r["used_llm"] and "GROQ_API_KEY" in r["llm_error"] and r["action"] == "alert_sent"


def test_guardrails():
    approved = ["Switch on the aerator now.", "Stop feeding for the next 6 hours.",
                "Re-check oxygen in 1 hour; if still low, change part of the water."]
    # Critical cannot be held back; old free-text steps and medicines are ignored
    d, n = agent.validate_decision({"alert": False, "why": "ok then", "steps": ["Add antibiotic to the pond"]}, "fallback why", approved, "Critical")
    assert d["alert"] is True and d["steps"] == approved and len(n) >= 2
    # a Warning may be held back
    d, _ = agent.validate_decision({"alert": False, "why": "fine, minor", "steps": []}, "f", approved, "Warning")
    assert d["alert"] is False
    # per-step checks: foreign topic, new number, new condition are rejected; a clean rewording is kept
    reply = {"alert": True, "why": "Oxygen is very low.", "steps": [
        {"action": 3, "text": "Check ammonia tomorrow."},
        {"action": 2, "text": "Stop feeding for the next 12 hours."},
        {"action": 1, "text": "Start the aerator right now."}]}
    d, _ = agent.validate_decision(reply, "f", approved, "Critical")
    assert d["steps"] == [approved[2], approved[1], "Start the aerator right now."]
    d, _ = agent.validate_decision({"alert": True, "why": "fine why", "steps": [
        {"action": 1, "text": "Start the aerator."}, {"action": 2, "text": "Stop feeding, but only if fish look weak."},
        {"action": 3, "text": "Check oxygen in an hour."}]}, "f", approved, "Critical")
    assert d["steps"][1] == approved[1]                      # new 'if' condition rejected
    # every approved action must appear exactly once, ids must be valid
    for bad in ([{"action": 1, "text": "Start the aerator."}],
                [{"action": 1, "text": "a b c"}, {"action": 1, "text": "d e f"}, {"action": 2, "text": "g h i"}],
                [{"action": 9, "text": "a b c"}, {"action": 2, "text": "d e f"}, {"action": 3, "text": "g h i"}]):
        d, _ = agent.validate_decision({"alert": True, "why": "fine why", "steps": bad}, "f", approved, "Critical")
        assert d["steps"] == approved
    # medicine words in 'why' fall back to the rule-based explanation
    d, _ = agent.validate_decision({"alert": True, "why": "Add an antibiotic now.", "steps": []}, "rule why", approved, "Critical")
    assert d["why"] == "rule why"


def test_ammonia_case_from_the_field_is_repaired():
    """Regression: the LLM once answered an ammonia emergency with oxygen advice and an oxygen-conditioned water change."""
    approved = ["Stop or reduce feeding.", "Change part of the water (about 20–30%).",
                "Re-check ammonia in 1 hour; if still high, change more water."]
    reply = {"alert": True, "why": "Ammonia is high and rising, which can poison the fish.", "steps": [
        {"action": 1, "text": "Turn on the aerator immediately."},
        {"action": 2, "text": "Replace 20-30% of the water."},
        {"action": 3, "text": "Check dissolved oxygen in one hour; if still low, replace 20-30% of the water."}]}
    d, _ = agent.validate_decision(reply, "f", approved, "Critical")
    assert d["steps"] == ["Stop or reduce feeding.", "Replace 20-30% of the water.", approved[2]]


def test_guidelines_are_limited_to_the_parameter_that_is_wrong():
    no_env(); con = make_db()
    pid = db.add_pond(con, "Pond 3", "Murrel")
    db.insert_readings(con, pid, simulator.generate("Murrel", 24, 10, "ammonia_spike", seed=2))
    tb = Toolbox(con, BUNDLE)
    amm = {g["source"] for g in tb.get_recommendation(pid)["guidelines"]}
    oxy = {g["source"] for g in tb.get_recommendation(1)["guidelines"]}
    assert amm and amm <= {"ammonia", "species_notes"}
    assert oxy and oxy <= {"low_oxygen", "species_notes"}


def test_warning_can_be_held_back_by_llm():
    no_env(); con = make_db(); os.environ["GROQ_API_KEY"] = "x"
    original = Toolbox.predict_risk
    Toolbox.predict_risk = lambda self, pid: {"available": True, "forecast": "Warning", "confidence": .9, "minutes_ahead": 30, "probabilities": {}}
    llm.chat_json = with_llm({"alert": False, "why": "Minor dip, watching it.", "steps": ["Re-check in 1 hour."], "reason": "minor"}, [])
    try:                           # pond 2 is healthy now; the Warning comes from the forecast only
        r = agent.run_agent(con, 2, BUNDLE)
    finally:
        Toolbox.predict_risk = original
    assert r["level"] == "Warning" and r["action"] == "no_alert" and db.get_alerts(con, 2).empty


def test_cooldown_force_and_escalation():
    no_env(); con = make_db()
    a = agent.run_agent(con, 1, BUNDLE, use_llm=False)
    b = agent.run_agent(con, 1, BUNDLE, use_llm=False)
    c = agent.run_agent(con, 1, BUNDLE, use_llm=False, force=True)
    assert a["action"] == "alert_sent" and b["action"] == "alert_suppressed" and c["action"] == "alert_sent"
    d = agent.run_agent(con, 1, BUNDLE, use_llm=False, now=pd.Timestamp.now() + pd.Timedelta(minutes=90))
    assert d["action"] == "alert_sent"          # cooldown over
    assert agent.run_agent(con, 1, BUNDLE, use_llm=False, send=False, force=True)["action"] == "dry_run"


def test_rag_finds_relevant_passages():
    assert rag.retrieve("low dissolved oxygen aeration", k=1)[0]["source"] == "low_oxygen"
    assert rag.retrieve("high ammonia", k=1)[0]["source"] == "ammonia"
    assert rag.retrieve("zzzz qqqq", k=2) == []


def test_config_env_file_and_priority():
    d = tempfile.mkdtemp(); p = type(config.ENV_PATH)(d) / ".env"
    p.write_bytes('\ufeff# comment\nA_KEY="abc"\nB_KEY = def \nEMPTY=\n'.encode("utf-8"))
    config.ENV_PATH = p; os.environ.pop("A_KEY", None)
    assert config.get("A_KEY") == "abc" and config.get("B_KEY") == "def" and config.get("EMPTY") is None
    os.environ["A_KEY"] = "fromenv"
    assert config.get("A_KEY") == "fromenv"; os.environ.pop("A_KEY")


# ---------- fake HTTP servers: exercise the real urllib code paths ----------
class Fake(BaseHTTPRequestHandler):
    script, seen = [], []

    def do_GET(self):
        self.do_POST(get=True)

    def do_POST(self, get=False):
        body = {} if get else json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        code, payload, extra = Fake.script.pop(0)
        if code == 0:                                   # simulate a dropped connection
            import socket
            self.request.shutdown(socket.SHUT_RDWR)
            return
        self.send_response(code)
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *a):
        pass


def serve(script):
    Fake.script, Fake.seen = list(script), []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def chat_reply(text):
    return (200, {"choices": [{"message": {"content": text}}]}, {})


def test_llm_http_success_headers_and_fenced_json():
    no_env()
    srv, url = serve([chat_reply('```json\n{"alert": true, "why": "x y z", "steps": ["a b c"]}\n```')])
    os.environ.update(GROQ_API_KEY="k123", GROQ_BASE_URL=url, GROQ_MODEL="m1")
    out = llm.chat_json("sys", "usr"); srv.shutdown()
    seen = Fake.seen[0]
    assert out["why"] == "x y z" and seen["path"] == "/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k123" and seen["headers"]["User-Agent"].startswith("aquapulse")
    assert seen["body"]["model"] == "m1" and seen["body"]["response_format"] == {"type": "json_object"}


def test_llm_retries_429_and_drops_json_mode_on_400():
    no_env(); import time; time.sleep = lambda s: None
    srv, url = serve([(429, {"error": "slow"}, {"retry-after": "1"}), chat_reply('{"alert": true}')])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url)
    assert llm.chat_json("s", "u") == {"alert": True}; srv.shutdown()
    srv, url = serve([(400, {"error": "no json mode"}, {}), chat_reply('{"ok": 1}')])
    os.environ["GROQ_BASE_URL"] = url
    assert llm.chat_json("s", "u") == {"ok": 1}; srv.shutdown()
    assert "response_format" in Fake.seen[0]["body"] and "response_format" not in Fake.seen[1]["body"]


def test_llm_errors_are_readable():
    no_env()
    srv, url = serve([(401, {"error": "bad key"}, {})]); os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url)
    try:
        llm.chat_json("s", "u"); assert False
    except llm.LLMError as e:
        assert "401" in str(e)
    srv.shutdown()
    srv, url = serve([chat_reply("not json at all")]); os.environ["GROQ_BASE_URL"] = url
    try:
        llm.chat_json("s", "u"); assert False
    except llm.LLMError as e:
        assert "valid JSON" in str(e)
    srv.shutdown()


def test_telegram_send_and_failure_never_leaks_token():
    no_env()
    srv, url = serve([(200, {"ok": True, "result": {}}, {}), (401, {"ok": False, "description": "Unauthorized"}, {})])
    os.environ.update(TELEGRAM_BOT_TOKEN="SECRET:TOKEN", TELEGRAM_CHAT_ID="42", TELEGRAM_BASE_URL=url)
    assert notify.telegram_configured()
    notify.send_telegram("hello")
    assert Fake.seen[0]["path"] == "/botSECRET:TOKEN/sendMessage" and Fake.seen[0]["body"] == {"chat_id": "42", "text": "hello", "disable_web_page_preview": True}
    try:
        notify.send_telegram("again"); assert False
    except notify.NotifyError as e:
        assert "401" in str(e) and "SECRET" not in str(e)
    srv.shutdown()


def test_agent_sends_via_telegram_when_configured_and_survives_telegram_failure():
    no_env(); con = make_db()
    srv, url = serve([(200, {"ok": True}, {}), (500, {"ok": False, "description": "boom"}, {})])
    os.environ.update(TELEGRAM_BOT_TOKEN="T", TELEGRAM_CHAT_ID="1", TELEGRAM_BASE_URL=url)
    a = agent.run_agent(con, 1, BUNDLE, use_llm=False)
    assert a["channel"] == "Telegram" and "Do now:" in Fake.seen[0]["body"]["text"]
    b = agent.run_agent(con, 1, BUNDLE, use_llm=False, force=True)
    assert b["channel"] == "Simulated (Telegram failed)" and len(db.get_alerts(con, 1)) == 2
    srv.shutdown()


def test_langgraph_path_matches_sequential():
    no_env(); con = make_db()
    class G:
        def __init__(s, schema): s.nodes, s.cond, s.edges, s.entry = {}, {}, {}, None
        def add_node(s, n, f): s.nodes[n] = f
        def set_entry_point(s, n): s.entry = n
        def add_conditional_edges(s, n, router, mapping): s.cond[n] = (router, mapping)
        def add_edge(s, a, b): s.edges[a] = b
        def compile(s):
            g = s
            class App:
                def invoke(self, state):
                    cur = g.entry
                    while cur != "__end__":
                        state = {**state, **g.nodes[cur](state)}
                        if cur in g.cond:
                            r, m = g.cond[cur]; cur = m[r(state)]
                        else:
                            cur = g.edges[cur]
                    return state
            return App()
    mod = types.ModuleType("langgraph.graph"); mod.StateGraph = G; mod.END = "__end__"
    pkg = types.ModuleType("langgraph"); sys.modules.update({"langgraph": pkg, "langgraph.graph": mod})
    try:
        lg = agent.run_agent(con, 1, BUNDLE, use_llm=False, send=False)
        ok = agent.run_agent(con, 2, BUNDLE, use_llm=False, send=False)
    finally:
        del sys.modules["langgraph"], sys.modules["langgraph.graph"]
    sq = agent.run_agent(con, 1, BUNDLE, use_llm=False, send=False)
    assert lg["engine"] == "langgraph" and sq["engine"] == "sequential" and ok["action"] == "monitor"
    assert lg["message"].splitlines()[:6] == sq["message"].splitlines()[:6]


def test_cooldown_is_checked_before_the_llm_call():
    no_env(); con = make_db(); os.environ["GROQ_API_KEY"] = "x"; calls = []
    llm.chat_json = with_llm(GOOD, calls)
    assert agent.run_agent(con, 1, BUNDLE)["action"] == "alert_sent" and len(calls) == 1
    again = agent.run_agent(con, 1, BUNDLE)
    assert again["action"] == "alert_suppressed" and len(calls) == 1      # no second API call
    assert agent.run_agent(con, 1, BUNDLE, force=True)["action"] == "alert_sent" and len(calls) == 2


def test_dropped_connection_becomes_a_clean_error_and_fallback():
    no_env()
    srv, url = serve([(0, {}, {})]); os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url)
    try:
        llm.chat_json("s", "u"); assert False
    except llm.LLMError as e:
        assert "connection" in str(e) or "network" in str(e)
    srv.shutdown()
    con = make_db()
    srv, url = serve([(0, {}, {}), (0, {}, {})])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url, TELEGRAM_BOT_TOKEN="T", TELEGRAM_CHAT_ID="1", TELEGRAM_BASE_URL=url)
    r = agent.run_agent(con, 1, BUNDLE)                 # LLM drops -> rules; Telegram drops -> logged
    assert not r["used_llm"] and r["llm_error"] and r["channel"] == "Simulated (Telegram failed)"
    srv.shutdown()


def test_reasoning_model_gets_low_effort_and_a_bigger_token_budget():
    no_env(); srv, url = serve([chat_reply('{"ok": 1}')])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url, GROQ_MODEL="openai/gpt-oss-120b")
    llm.chat_json("s", "u"); srv.shutdown()
    b = Fake.seen[0]["body"]
    assert b["reasoning_effort"] == "low" and b["max_tokens"] >= 1000 and b["model"] == "openai/gpt-oss-120b"


def test_bad_model_name_recovers_by_picking_a_valid_chat_model():
    no_env()
    models = (200, {"data": [{"id": "whisper-large-v3"}, {"id": "meta-llama/llama-prompt-guard-2-22m"},
                             {"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}, {"id": "canopylabs/orpheus-v1-english"}]}, {})
    srv, url = serve([(404, {"error": {"code": "model_not_found", "message": "gone"}}, {}), models, chat_reply('{"ok": 2}')])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url, GROQ_MODEL="llama-3.3-70b-versatile")
    assert llm.chat_json("s", "u") == {"ok": 2}; srv.shutdown()
    assert Fake.seen[0]["body"]["model"] == "llama-3.3-70b-versatile" and Fake.seen[2]["body"]["model"] == "openai/gpt-oss-120b"
    assert llm.current_model() == "openai/gpt-oss-120b"
    assert llm.pick_model(["whisper-large-v3", "openai/gpt-oss-safeguard-20b", "qwen/qwen3.8-27b"]) == "qwen/qwen3.8-27b"
    assert llm.pick_model(["whisper-large-v3", "orpheus"]) is None


def test_empty_or_truncated_reply_is_a_clean_error():
    no_env(); srv, url = serve([(200, {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}, {})])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url)
    try:
        llm.chat_json("s", "u"); assert False
    except llm.LLMError as e:
        assert "ran out of tokens" in str(e)
    srv.shutdown()


def test_unsupported_parameters_are_dropped_one_by_one_on_400():
    no_env()
    srv, url = serve([(400, {"error": "x"}, {}), (400, {"error": "y"}, {}), chat_reply('{"ok": 3}')])
    os.environ.update(GROQ_API_KEY="k", GROQ_BASE_URL=url, GROQ_MODEL="openai/gpt-oss-20b")
    assert llm.chat_json("s", "u") == {"ok": 3}; srv.shutdown()
    b = [x["body"] for x in Fake.seen]
    assert "response_format" in b[0] and "response_format" not in b[1] and "reasoning_effort" in b[1] and "reasoning_effort" not in b[2]


def test_get_chat_ids_finds_the_chat_and_never_leaks_the_token():
    no_env()
    updates = {"ok": True, "result": [{"update_id": 1, "message": {"chat": {"id": 555123, "first_name": "Pavan"}, "text": "hi"}},
                                      {"update_id": 2, "message": {"chat": {"id": 555123, "first_name": "Pavan"}, "text": "again"}}]}
    srv, url = serve([(200, updates, {}), (200, {"ok": True, "result": []}, {}), (401, {"ok": False, "description": "Unauthorized"}, {})])
    os.environ.update(TELEGRAM_BOT_TOKEN="SECRET:TOKEN", TELEGRAM_BASE_URL=url)
    assert notify.get_chat_ids() == {555123: "Pavan"}
    assert Fake.seen[0]["path"] == "/botSECRET:TOKEN/getUpdates"
    assert notify.get_chat_ids() == {}
    try:
        notify.get_chat_ids(); assert False
    except notify.NotifyError as e:
        assert "401" in str(e) and "SECRET" not in str(e)
    srv.shutdown()
    os.environ.pop("TELEGRAM_BOT_TOKEN")
    try:
        notify.get_chat_ids(); assert False
    except notify.NotifyError as e:
        assert "TELEGRAM_BOT_TOKEN" in str(e)
