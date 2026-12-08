"""Phase 5: the AI agent.   observe -> (reason) -> act

observe  : calls 5 tools (readings, anomalies, forecast, explanation, recommendation + guidelines)
reason   : ONE LLM call decides whether to message the farmer and writes the explanation and steps
act      : sends the alert (Telegram, or logged) unless suppressed by the cooldown
Only Warning/Critical situations reach the LLM, so a healthy pond costs 0 API calls.

Safety rails (the LLM cannot override them):
  * the risk LEVEL comes from rules + the ML model, never from the LLM
  * Critical always alerts; the LLM may only hold back a Warning
  * steps containing medicines/chemicals are rejected and replaced by the rule-based steps
  * if the LLM is missing, rate-limited or returns junk, a rule-based message is used instead
The same node functions run on LangGraph when it is installed, otherwise in a plain sequence.
"""
import html
import json
import re
from typing import TypedDict

import pandas as pd

from . import config, db, explain, llm
from .monitoring import RANK, overall_risk, row_statuses
from .thresholds import LABELS, PARAMS
from .tools import Toolbox, AGENT_CHANNELS, fmt_value

BANNED = ["antibiotic", "formalin", "permanganate", "copper sulphate", "copper sulfate", "malachite",
          "chemical", "medicine", "medication", "drug", "disinfectant"]
LEVELS = {0: "OK", 1: "Warning", 2: "Critical"}


class AgentState(TypedDict, total=False):
    pond_id: int
    facts: dict
    level: str
    decision: dict
    used_llm: bool
    llm_error: str
    action: str
    message: str
    channel: str
    trace: list
    recovery: bool


SYSTEM_PROMPT = (
    "You are AquaPulse, an assistant that helps small-scale fish farmers act on pond water-quality alerts. "
    "Use ONLY the JSON facts and guideline passages in the user message. Never invent readings or numbers. "
    "Do not recommend medicines, antibiotics or chemicals. Write for a farmer: short, plain sentences. "
    "Reply with ONE JSON object and nothing else, with these keys: "
    '"alert" (true or false: should the farmer be messaged now?), '
    '"why" (one or two plain sentences, at most 40 words: say what is wrong and what it can do to the fish; '
    'do not just repeat the reading or the word Critical), '
    '"steps" (a list of objects like {"action": 2, "text": "..."}; "action" is an id from approved_actions. '
    "Include EVERY approved action exactly once, most urgent first. You may simplify the wording of each action "
    "but you must NOT add new actions, new conditions or new numbers), "
    '"reason" (one sentence of reasoning for the log). '
    'If "level" is "Critical", "alert" must be true.')


def _pick_steps(steps, n=5):
    return steps if len(steps) <= n else steps[:n - 1] + steps[-1:]


def _cap(s):
    return s[:1].upper() + s[1:] if s else s


_CATS = {"aeration": ("aerat", "oxygen", "paddle"), "feeding": ("feed",), "water": ("water",),
         "ammonia": ("ammonia",), "fish_check": ("inspect", "gasp", "disease", "stress")}


def _cats(text):
    t = text.lower()
    return {c for c, keys in _CATS.items() if any(k in t for k in keys)}


def _numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _step_text_ok(text, approved):
    """A reworded step is accepted only if it stays inside the approved action: same topics,
    no new numbers, no new 'if' condition, no medicines/chemicals."""
    if not (isinstance(text, str) and 3 <= len(text.strip()) <= 160):
        return False
    low = text.lower()
    if any(b in low for b in BANNED):
        return False
    if not _cats(text) <= _cats(approved):
        return False
    if not _numbers(text) <= _numbers(approved):
        return False
    if re.search(r"\bif\b", low) and not re.search(r"\bif\b", approved.lower()):
        return False
    return True


def validate_decision(obj, fallback_why, approved, level):
    """Return (decision, notes). The LLM may reword and reorder the approved actions, nothing more.
    Anything unusable is replaced by the rule-based text."""
    notes = []
    if not isinstance(obj, dict):
        obj, notes = {}, ["LLM output was not an object"]
    alert = obj.get("alert", True)
    alert = alert if isinstance(alert, bool) else True
    if level == "Critical" and not alert:
        alert = True
        notes.append("LLM tried to hold a Critical alert: overridden")
    why = obj.get("why")
    if not (isinstance(why, str) and 3 <= len(why.strip()) <= 300) or any(b in why.lower() for b in BANNED):
        why = fallback_why
        notes.append("used rule-based explanation")
    steps, items = None, obj.get("steps")
    if isinstance(items, list) and items and all(isinstance(i, dict) for i in items):
        ids = [i.get("action") for i in items]
        valid_ids = all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= len(approved) for x in ids)
        if valid_ids and sorted(ids) == list(range(1, len(approved) + 1)):      # every approved action exactly once
            steps = []
            for i in items:
                base = approved[i["action"] - 1]
                if _step_text_ok(i.get("text"), base):
                    steps.append(i["text"].strip())
                else:
                    steps.append(base)
                    notes.append(f"action {i['action']}: reworded text rejected, approved text used")
    if steps is None:
        steps = list(approved)
        notes.append("used the approved rule-based steps")
    reason = obj.get("reason") if isinstance(obj.get("reason"), str) else ""
    return {"alert": alert, "why": why.strip(), "steps": steps, "reason": reason[:200]}, notes


def build_alert_text(facts, level, why, steps, now):
    icon = "🔴" if level == "Critical" else "🟠"
    lines = [f"{icon} {facts['headline']}", f"{facts['pond']} · {facts['species']}", ""]
    if facts.get("reading_line"):
        lines += [facts["reading_line"], ""]
    lines += [f"Why? {why}", "", "Do now:"] + [f"{i}. {s}" for i, s in enumerate(steps, 1)]
    lines += ["", now.strftime("%I:%M %p").lstrip("0")]
    if config.get("DASHBOARD_URL"):
        lines.append(f"Dashboard: {config.get('DASHBOARD_URL')}")
    return "\n".join(lines)


def _recent_agent_alert(con, pond_id, level, now, cooldown_min):
    """Most recent alert sent BY THE AGENT for this pond, if it is recent and at least as severe."""
    for r in db.get_alerts(con, pond_id, 20).itertuples():
        if r.channel in AGENT_CHANNELS:
            age = (now - pd.to_datetime(r.ts)).total_seconds() / 60
            if age <= cooldown_min and RANK.get(r.level, 0) >= RANK[level]:
                return r.ts, r.level
            return None
    return None


_BLOCK = {"until": None}      # LLM paused after an error (back-off), so a broken key cannot be hit every few seconds


def _last_agent_alert_row(con, pond_id):
    for r in db.get_alerts(con, pond_id, 20).itertuples():
        if r.channel in AGENT_CHANNELS:
            return r
    return None


def _recent_hold(con, pond_id, level, now, hold_min):
    """If the LLM recently held this same level back, do not ask it again straight away."""
    last = db.get_last_run(con, pond_id, ("no_alert", "alert_sent"))
    if last and last[2] == "no_alert" and last[1] == level:
        if (now - pd.to_datetime(last[0])).total_seconds() / 60 <= hold_min:
            return last
    return None


def _recovery_due(con, pond_id, species, df, now, stable=6, max_age_h=24):
    """True when a Warning/Critical alert went out recently and the pond has now been safe for `stable` readings."""
    last = _last_agent_alert_row(con, pond_id)
    if not last or last.level not in ("Warning", "Critical"):
        return False
    if (now - pd.to_datetime(last.ts)).total_seconds() > max_age_h * 3600 or len(df) < stable:
        return False
    return all(overall_risk(row_statuses(species, r)) == "OK" for _, r in df.tail(stable).iterrows())


def make_nodes(tb, use_llm, send, force, now):
    def add(state, **entry):
        return state.get("trace", []) + [{"step": len(state.get("trace", [])) + 1, **entry}]

    def observe(state):
        pid = state["pond_id"]
        trace = state.get("trace", [])
        state = {**state, "trace": trace}
        rd = tb.get_latest_readings(pid)
        state["trace"] = add(state, kind="tool", name="get_latest_readings",
                             summary=f"{rd.get('pond')} ({rd.get('species')}): risk now {rd.get('risk_now')}")
        an = tb.detect_anomaly(pid)["anomalies"]
        state["trace"] = add(state, kind="tool", name="detect_anomaly",
                             summary="; ".join(f"{LABELS[p][0]} {t}" for p, t in an.items()) or "no sudden changes")
        fc = tb.predict_risk(pid)
        state["trace"] = add(state, kind="tool", name="predict_risk",
                             summary=(f"{fc['forecast']} in {fc['minutes_ahead']} min ({fc['confidence']*100:.0f}%)"
                                      if fc["available"] else f"unavailable: {fc['reason']}"))
        quiet = rd["risk_now"] == "OK" and fc["available"] and fc["forecast"] == "OK"
        ex = {"available": False} if quiet else tb.explain_prediction(pid)
        state["trace"] = add(state, kind="tool", name="explain_prediction",
                             summary=("skipped: all clear" if quiet else
                                      f"{ex['text']} [{ex['method']}]" if ex["available"] else "unavailable"))
        rec = tb.get_recommendation(pid)
        state["trace"] = add(state, kind="tool", name="get_recommendation",
                             summary=f"{len(rec['steps'])} steps; guidelines: "
                                     f"{', '.join(g['source'] for g in rec['guidelines']) or 'none'}")

        species, df = rd["species"], tb.df(pid)
        risk_now = rd["risk_now"]
        fc_class = fc["forecast"] if fc["available"] else None
        level = LEVELS[max(RANK[risk_now], RANK[fc_class] if fc_class else 0)]

        bad = [p for p in PARAMS if rd["readings"][p]["status"] != "OK"]
        if bad:        # worst parameters first; when several are equally bad, follow the model's own main driver
            worst = max(RANK[rd["readings"][p]["status"]] for p in bad)
            tied = [p for p in bad if RANK[rd["readings"][p]["status"]] == worst]
            top = ex.get("top") if ex.get("top") in tied else max(tied, key=lambda p: p == "do")
        else:
            top = ex.get("top") if ex["available"] else None
        headline = reading_line = driver = None
        if top:
            r = rd["readings"][top]
            driver = explain.driver_text(species, top, df)
            reading_line = f"{r['label']}: {fmt_value(top, r['value'])} {r['unit']}".rstrip()
            if r["trend"]:
                reading_line += f", {r['trend']}"
            if bad:
                lowhigh = "low" if " is low" in driver else ("high" if " is high" in driver else "")
                what = f"{lowhigh + ' ' if lowhigh else ''}{r['label'].lower()}"
                if RANK[risk_now] < RANK[level]:        # the pond is not at this level yet: the model expects it soon
                    headline = f"{level.upper()} expected within {fc['minutes_ahead']} min: {what}"
                else:
                    headline = f"{level.upper()}: {what}"
            else:
                headline = f"{level.upper()} forecast in {fc['minutes_ahead']} min: {r['label'].lower()}"
        else:
            headline = f"{level.upper()}: check the pond"
        facts = {"pond": rd["pond"], "species": species, "time": rd["timestamp"], "level": level,
                 "risk_now": risk_now,
                 "forecast": ({"class": fc_class, "confidence": round(fc["confidence"], 2),
                               "minutes_ahead": fc["minutes_ahead"]} if fc["available"] else None),
                 "readings": {p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rd["readings"][p].items()}
                              for p in PARAMS},
                 "anomalies": an, "model_explanation": ex.get("text") if ex["available"] else None,
                 "rule_steps": rec["steps"], "rule_reason": rec["reason"],
                 "guidelines": [{"source": g["source"], "text": g["text"][:300]} for g in rec["guidelines"]],
                 "headline": headline, "reading_line": reading_line, "driver": driver}
        out = {"facts": facts, "level": level, "trace": state["trace"]}
        if level != "OK" and send and not force:
            recent = _recent_agent_alert(tb.con, pid, level, now, float(config.get("ALERT_COOLDOWN_MIN", 60)))
            if recent:
                out["decision"] = {"alert": False, "why": "", "steps": [], "reason": "cooldown"}
                out["action"] = "alert_suppressed"
                out["trace"] = add(out, kind="decision", name="cooldown",
                                   summary=f"Not sent: a {recent[1]} alert was already sent at {recent[0][11:16]} "
                                           "(no LLM call needed)")
            elif level == "Warning":
                held = _recent_hold(tb.con, pid, level, now, float(config.get("HOLD_MIN", 10)))
                if held:
                    out["decision"] = {"alert": False, "why": "", "steps": [], "reason": "recently held back"}
                    out["action"] = "no_alert_recent"
                    out["trace"] = add(out, kind="decision", name="hold",
                                       summary=f"Not asking the LLM again: it held this Warning back at {held[0][11:16]}")
        if level == "OK":
            out["decision"] = {"alert": False, "why": "", "steps": [], "reason": "All readings and the forecast are safe."}
            out["action"] = "monitor"
            out["trace"] = add(out, kind="decision", name="monitor",
                               summary="All clear: no LLM call, no alert")
            if send and _recovery_due(tb.con, pid, species, df, now):
                out["recovery"] = True
                out["trace"] = add(out, kind="decision", name="recovery",
                                   summary="Safe for the last hour after a recent alert: sending a recovery notice")
        return out

    def reason(state):
        facts, level = state["facts"], state["level"]
        fb_why = (_cap(facts["driver"]) + ".") if facts.get("driver") else _cap(facts["rule_reason"]) + "."
        approved = _pick_steps(facts["rule_steps"])
        fb_steps = approved
        used, err, raw = False, None, None
        if use_llm and config.get("GROQ_API_KEY"):
            budget = int(config.get("MAX_LLM_CALLS_PER_DAY", 100))
            used_today = db.count_llm_calls_since(tb.con, now.normalize())
            blocked = _BLOCK["until"]
            if blocked is not None and now < blocked:
                err = f"LLM paused after an error until {blocked:%H:%M}"
            elif used_today >= budget:
                err = f"daily LLM budget reached ({used_today}/{budget})"
            else:
                lang = config.get("AGENT_LANGUAGE", "English")
                prompt = SYSTEM_PROMPT + ("" if lang.lower() == "english" else
                                          f' Write "why" and every step "text" in {lang}.')
                llm_facts = {k: v for k, v in facts.items() if k not in ("rule_steps", "headline", "reading_line", "driver")}
                llm_facts["approved_actions"] = [{"id": i, "action": a} for i, a in enumerate(approved, 1)]
                try:
                    raw = llm.chat_json(prompt, json.dumps(llm_facts, ensure_ascii=False))
                    used = True
                except llm.LLMError as e:
                    err = str(e)
                    _BLOCK["until"] = now + pd.Timedelta(minutes=float(config.get("LLM_BACKOFF_MIN", 5)))
        elif use_llm:
            err = "no GROQ_API_KEY found"
        decision, notes = validate_decision(raw if used else None, fb_why, approved, level)
        if not used:
            decision["alert"] = True
            notes = []
        model_name = llm.current_model()
        summary = (f"LLM ({model_name}): alert={decision['alert']}" + (f"; {'; '.join(notes)}" if notes else "")
                   if used else f"rule-based fallback ({err or 'LLM turned off'})")
        out = {"decision": decision, "used_llm": used, "trace": add(state, kind="llm", name="reason", summary=summary)}
        if err:
            out["llm_error"] = err
        return out

    def act(state):
        facts, level, dec = state["facts"], state["level"], state["decision"]
        if not dec["alert"]:
            return {"action": "no_alert", "trace": add(state, kind="decision", name="no_alert",
                                                       summary="Agent decided not to message the farmer yet")}
        text = build_alert_text(facts, level, dec["why"], dec["steps"], now)
        out = {"message": text}
        pid = state["pond_id"]
        res = tb.send_alert(pid, level, text, dry_run=not send)
        action = "dry_run" if not send else "alert_sent"
        summary = (f"{res['channel']}" + (f" ({res['error']})" if res["error"] else ""))
        out.update(action=action, channel=res["channel"], trace=add(state, kind="tool", name="send_alert", summary=summary))
        return out

    def recover(state):
        facts = state["facts"]
        vals = " · ".join(f"{facts['readings'][p]['label']} {fmt_value(p, facts['readings'][p]['value'])} "
                          f"{facts['readings'][p]['unit']}".strip() for p in ("do", "ammonia"))
        text = "\n".join([f"✅ RECOVERED: {facts['pond']} · {facts['species']}", "",
                          "All readings are back in the safe range.", vals, "", now.strftime("%I:%M %p").lstrip("0")])
        res = tb.send_alert(state["pond_id"], "Recovered", text, dry_run=not send)
        return {"action": "recovered" if send else "dry_run", "message": text, "channel": res["channel"],
                "trace": add(state, kind="tool", name="send_alert", summary=f"recovery notice: {res['channel']}")}

    return observe, reason, act, recover


def _route(state):
    if state["level"] == "OK":
        return "recover" if state.get("recovery") else "end"
    return "end" if state.get("action") in ("alert_suppressed", "no_alert_recent") else "reason"


def _run_graph(nodes, state, engine_pref):
    observe, reason, act, recover = nodes
    if engine_pref != "0":
        try:
            from langgraph.graph import StateGraph, END
            g = StateGraph(AgentState)
            g.add_node("observe", observe)
            g.add_node("reason", reason)
            g.add_node("act", act)
            g.add_node("recover", recover)
            g.set_entry_point("observe")
            g.add_conditional_edges("observe", _route, {"reason": "reason", "recover": "recover", "end": END})
            g.add_edge("reason", "act")
            g.add_edge("act", END)
            g.add_edge("recover", END)
            app = g.compile()
        except Exception:
            app = None
        if app is not None:
            return app.invoke(state), "langgraph"
    state = {**state, **observe(state)}
    nxt = _route(state)
    if nxt == "reason":
        state = {**state, **reason(state)}
        state = {**state, **act(state)}
    elif nxt == "recover":
        state = {**state, **recover(state)}
    return state, "sequential"


def run_agent(con, pond_id, bundle=None, use_llm=True, send=True, force=False, now=None, log="all"):
    now = now or pd.Timestamp.now()
    tb = Toolbox(con, bundle)
    nodes = make_nodes(tb, use_llm, send, force, now)
    final, engine = _run_graph(nodes, {"pond_id": int(pond_id), "trace": []}, config.get("AQUAPULSE_USE_LANGGRAPH", "1"))
    dec = final.get("decision", {})
    result = {"pond_id": int(pond_id), "pond": final["facts"]["pond"], "species": final["facts"]["species"],
              "level": final["level"], "action": final.get("action", "monitor"), "engine": engine,
              "used_llm": bool(final.get("used_llm", False)), "llm_error": final.get("llm_error"),
              "message": final.get("message"), "channel": final.get("channel"), "why": dec.get("why"),
              "steps": dec.get("steps", []), "reason": dec.get("reason"), "trace": final["trace"],
              "facts": final["facts"]}
    if log == "all" or result["action"] not in ("monitor", "alert_suppressed", "no_alert_recent"):
        db.log_agent_run(con, int(pond_id), result["level"], result["action"], result["used_llm"],
                         (result["message"] or result["reason"] or "")[:500], json.dumps(final["trace"]))
    return result
