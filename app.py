"""AquaPulse AI: Streamlit dashboard (phase 2 version).
Run:  streamlit run app.py      (after:  python run_demo.py)

Note: the 'Why this risk?' bars are a rule-based placeholder; SHAP replaces them in phase 4.
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import db
from src import agent as agent_mod, config as cfg, llm as llm_mod, notify
from src import model as risk_model
from src.explain import explain_latest
from src.monitoring import (row_statuses, overall_risk, detect_anomalies, recommend, RANK)
from src.thresholds import SPECIES_THRESHOLDS, PARAMS, LABELS
from src.theme import PALETTE as C, STATUS_STYLE

st.set_page_config(page_title="AquaPulse AI", page_icon="🐟", layout="wide")

CSS = f"""
<style>
.stApp {{ background: linear-gradient(180deg, {C['bg']} 0%, #FFFFFF 100%); color: {C['text']}; }}
[data-testid="stSidebar"] {{ background: {C['sidebar']}; }}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] span {{ color: {C['sidebar_text']}; }}
.block-container {{ padding-top: 1.5rem; max-width: 1250px; }}
.card {{ background: {C['card']}; border-radius: 16px; padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(11,85,99,.10); margin-bottom: 12px; }}
.card h4 {{ margin: 0 0 8px 0; color: {C['text']}; font-size: 1.05rem; }}
.metric .m-label {{ color: {C['muted']}; font-size: .9rem; }}
.metric .m-value {{ font-size: 2rem; font-weight: 700; color: {C['text']}; line-height: 1.2; }}
.metric .unit {{ font-size: .95rem; font-weight: 400; color: {C['muted']}; }}
.pill {{ display: inline-block; padding: 2px 16px; border-radius: 999px; font-weight: 600;
        font-size: .85rem; border: 1.5px solid; }}
.banner {{ border-radius: 14px; padding: 14px 20px; margin-bottom: 14px; border: 1.5px solid; }}
.banner .t {{ font-size: 1.4rem; font-weight: 800; }}
.banner .s {{ font-size: .95rem; }}
.rec li {{ margin-bottom: 4px; }}
[class*="st-key-card"] {{ background: {C['card']}; border-radius: 16px; padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(11,85,99,.10); margin-bottom: 12px; }}
[class*="st-key-card"] h4 {{ margin: 0 0 6px 0; padding: 0; color: {C['text']}; font-size: 1.05rem; }}
.title {{ font-size: 2rem; font-weight: 800; color: {C['text']}; margin: 0; }}
.brand {{ font-size: 1.6rem; font-weight: 800; color: {C['sidebar_text']}; }}
.tag {{ color: {C['sidebar_text']}; font-size: .8rem; opacity: .85; }}
div.stButton > button {{ border-radius: 999px; border: 1.5px solid {C['primary_dark']};
        background: {C['primary_dark']}; color: white; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_bundle(mtime):
    return risk_model.load_bundle()


def _model_mtime():
    return risk_model.MODEL_PATH.stat().st_mtime if risk_model.MODEL_PATH.exists() else 0


@st.cache_data(show_spinner=False)
def get_expl(pond_id, last_ts, _df, species, mtime):
    """Explanation of the forecast (cached per pond + newest reading)."""
    return explain_latest(get_bundle(mtime), _df, species)


def pill(status):
    fg, bg = STATUS_STYLE[status]
    return (f"<span class='pill' style='color:{C[fg]};background:{C[bg]};"
            f"border-color:{C[fg]}'>{status}</span>")


def cause_phrase(species, param, value, status):
    name = LABELS[param][0].lower()
    r = SPECIES_THRESHOLDS[species][param]
    if r["type"] == "low_bad":
        return f"low {name}"
    if r["type"] == "high_bad":
        return f"high {name}"
    lo, hi = r["ok"]
    return f"{'low' if value < lo else 'high'} {name}"


def severity_scores(statuses):
    w = {"OK": 0.08, "Warning": 0.45, "Critical": 1.0}
    return {p: w[s] for p, s in statuses.items()}


# ---------------- first-run setup ----------------
# On Streamlit Community Cloud the data/ and models/ folders start empty (they are not in git),
# so the demo data and the model are created once, on the first start.
@st.cache_resource(show_spinner="First start: preparing demo data and training the model (1-3 minutes)...")
def first_run_setup():
    import subprocess
    import sys
    from run_demo import seed
    root = Path(__file__).parent
    con0 = db.connect()
    if db.get_ponds(con0).empty:
        seed(con0, healthy=False, verbose=False)
    if not (risk_model.MODEL_PATH.exists() and (root / "reports" / "metrics.json").exists()):
        subprocess.run([sys.executable, "train_model.py"], cwd=root, check=True)
    return True


first_run_setup()


# ---------------- sidebar ----------------
con = db.connect()
ponds = db.get_ponds(con)
if ponds.empty:
    st.error("No data yet. Run `python run_demo.py` first, then reload this page.")
    st.stop()

with st.sidebar:
    st.markdown("<div class='brand'>🐟 AquaPulse AI</div><div class='tag'>Smart Farms. Healthy Waters.</div>",
                unsafe_allow_html=True)
    st.markdown("---")
    pond_name = st.selectbox("Pond", ponds["name"])
    pond = ponds[ponds["name"] == pond_name].iloc[0]
    species = pond["species"]
    st.markdown(f"**Species:** {species}")
    hours = {"Last 6 hours": 6, "Last 12 hours": 12, "Last 24 hours": 24}[
        st.selectbox("Time range", ["Last 6 hours", "Last 12 hours", "Last 24 hours"], index=2)]
    auto = st.toggle("Auto-refresh (10 s)", value=True)
    st.markdown("---")
    page = st.radio("Menu", ["Live status", "Live demo", "AI agent", "History and trends", "Alerts log", "Species limits", "Model performance"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.caption("Data source: simulator")


def live_view():
    con = db.connect()
    df = db.get_readings(con, int(pond["id"]), limit=3000)
    if df.empty:
        st.warning("No readings for this pond.")
        return
    last = df.iloc[-1]
    st_map = row_statuses(species, last)
    risk = overall_risk(st_map)
    anomalies = detect_anomalies(df)
    fg, bg = STATUS_STYLE[risk]

    st.markdown(f"<p class='title'>{pond_name} · {species}</p>", unsafe_allow_html=True)
    st.caption(f"Last reading: {last['ts']:%d %b %Y, %H:%M}")

    # banner
    if risk == "OK":
        head, sub = "ALL CLEAR: pond is healthy", "All five readings are inside the safe range."
    else:
        worst = max(PARAMS, key=lambda p: (RANK[st_map[p]], p == "do"))
        head = f"{risk.upper()}: {cause_phrase(species, worst, last[worst], st_map[worst])}"
        sub = "See the recommendation below."
        if anomalies:
            sub = "Sudden change detected. " + sub
    st.markdown(f"<div class='banner' style='background:{C[bg]};border-color:{C[fg]};color:{C[fg]}'>"
                f"<div class='t'>{head}</div><div class='s'>{sub}</div></div>", unsafe_allow_html=True)

    # five cards
    cols = st.columns(5)
    for col, p in zip(cols, PARAMS):
        label, unit = LABELS[p]
        s = st_map[p]
        sfg, sbg = STATUS_STYLE[s]
        val = f"{last[p]:.3f}" if p == "ammonia" else (f"{last[p]:.0f}" if p == "turbidity" else f"{last[p]:.1f}")
        border = f"border:1.5px solid {C[sfg]};background:{C[sbg]};" if s != "OK" else ""
        col.markdown(f"<div class='card metric' style='{border}'><div class='m-label'>{label}</div>"
                     f"<div class='m-value'>{val} <span class='unit'>{unit}</span></div>{pill(s)}</div>",
                     unsafe_allow_html=True)

    # model forecast (phase 3) + explanation (phase 4)
    bundle = get_bundle(_model_mtime())
    stale = bundle is not None and f"sp_{species}" not in bundle["features"]
    if stale:
        st.warning("The saved model was trained for a different species list. "
                   "Run `python train_model.py` in the terminal, then reload this page.")
    fc = risk_model.predict_latest(bundle, df, species) if bundle and not stale else None
    expl = get_expl(int(pond["id"]), str(last["ts"]), df, species, _model_mtime()) if bundle and not stale else None
    if fc:
        cls, probs = fc
        why_line = (f"<br><span style='color:{C['muted']}'>{expl['text']}</span>" if expl else "")
        st.markdown(
            f"<div class='card' style='padding:10px 18px'>🔮 <b>Model forecast, next {bundle['horizon_min']} min:</b> "
            f"{pill(cls)} <span style='color:{C['muted']}'>(confidence {probs[cls]*100:.0f}%)</span>"
            f" &nbsp;·&nbsp; right now: {pill(risk)}{why_line}</div>", unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    # DO trend
    with left:
        view = df[df["ts"] >= df["ts"].max() - pd.Timedelta(hours=hours)]
        r = SPECIES_THRESHOLDS[species]["do"]
        fig = go.Figure(go.Scatter(x=view["ts"], y=view["do"], mode="lines",
                                   line=dict(color=C["primary"], width=3), name="DO"))
        fig.add_hline(y=r["ok_min"], line_dash="dash", line_color=C["ok"],
                      annotation_text=f"Safe: {r['ok_min']:g} or more", annotation_position="top right")
        fig.add_hline(y=r["crit_below"], line_dash="dash", line_color=C["critical"],
                      annotation_text=f"Danger: below {r['crit_below']:g}", annotation_position="bottom right")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", yaxis_title="mg/L", showlegend=False,
                          yaxis=dict(range=[0, max(8, view["do"].max() + 1)]))
        with st.container(key="card_do"):
            st.markdown(f"#### Dissolved oxygen, {hours} hours (mg/L)")
            st.plotly_chart(fig, width="stretch")
    # why this risk: SHAP (or occlusion) explanation of the model forecast
    with right:
        with st.container(key="card_why"):
            st.markdown("#### Why this risk?")
            if expl is not None:
                if expl["target"] == "OK":
                    st.success(expl["text"])
                else:
                    st.markdown(expl["text"])
                    sc = expl["scores"]
                    order = sorted(PARAMS, key=lambda p: sc[p])
                    colors = [C["critical"] if p == expl["top"] else (C["primary"] if sc[p] > 0 else "#B8C7CC")
                              for p in order]
                    fig2 = go.Figure(go.Bar(x=[sc[p] for p in order], y=[LABELS[p][0] for p in order],
                                            orientation="h", marker_color=colors))
                    fig2.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10),
                                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       xaxis=dict(visible=False))
                    st.plotly_chart(fig2, width="stretch")
                    st.caption(f"{expl['method']} contributions towards the '{expl['target']}' forecast. "
                               "Grey bars push the other way.")
            elif risk == "OK":
                st.success("No risk drivers. All five readings are inside the safe range.")
            else:
                st.info("Run `python train_model.py` to enable model explanations.")

    # recommendation + alerts
    a, b = st.columns(2)
    with a:
        steps, why = recommend(species, last, anomalies)
        with st.container(key="card_rec"):
            st.markdown("#### Recommendation")
            st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
            st.caption(f"Reason: {why}.")
            c1, c2, _ = st.columns([1, 1, 1])
            if c1.button("✔ Helpful", key="h"):
                db.save_feedback(con, int(pond["id"]), True); st.toast("Thanks, feedback saved.")
            if c2.button("✖ Not helpful", key="nh"):
                db.save_feedback(con, int(pond["id"]), False); st.toast("Thanks, feedback saved.")
    with b:
        al = db.get_alerts(con, int(pond["id"]), 5)
        rows = "".join(f"<tr><td>{r.ts[11:16]}</td><td>{pill(r.level)}</td><td>{r.channel}</td></tr>"
                       for r in al.itertuples()) or "<tr><td>No alerts yet</td></tr>"
        st.markdown(f"<div class='card'><h4>Alerts sent</h4><table style='width:100%'>{rows}</table></div>",
                    unsafe_allow_html=True)

    # recent readings
    rec = df.tail(6).iloc[::-1].copy()
    rec["Risk"] = [overall_risk(row_statuses(species, r)) for _, r in rec.iterrows()]
    body = "".join(
        f"<tr><td>{r.ts:%H:%M}</td><td>{r.ph:.1f}</td><td>{r.temperature:.1f}</td><td>{r.do:.1f}</td>"
        f"<td>{r.ammonia:.3f}</td><td>{r.turbidity:.0f}</td><td>{pill(r.Risk)}</td></tr>"
        for r in rec.itertuples())
    st.markdown("<div class='card'><h4>Recent readings</h4><table style='width:100%;text-align:left'>"
                "<tr><th>Time</th><th>pH</th><th>Temp (°C)</th><th>DO (mg/L)</th><th>Ammonia (mg/L)</th>"
                f"<th>Turbidity (NTU)</th><th>Risk</th></tr>{body}</table></div>", unsafe_allow_html=True)


if page == "Live status":
    (st.fragment(run_every=10)(live_view) if auto else live_view)()
elif page == "History and trends":
    df = db.get_readings(con, int(pond["id"]), limit=3000)
    df = df[df["ts"] >= df["ts"].max() - pd.Timedelta(hours=hours)]
    st.markdown(f"<p class='title'>History · {pond_name} ({species})</p>", unsafe_allow_html=True)
    for p in PARAMS:
        fig = go.Figure(go.Scatter(x=df["ts"], y=df[p], mode="lines", line=dict(color=C["primary"], width=2.5)))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), title=f"{LABELS[p][0]} {LABELS[p][1]}",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
elif page == "Alerts log":
    st.markdown("<p class='title'>Alerts log</p>", unsafe_allow_html=True)
    st.dataframe(db.get_alerts(con, int(pond["id"]), 100), width="stretch")
elif page == "Live demo":
    st.markdown("<p class='title'>Live demo</p>", unsafe_allow_html=True)
    st.markdown("New readings stream in every few seconds and the AI agent watches every pond by itself. "
                "Start an incident below, then open **Live status** (auto-refresh on) and your Telegram chat.")
    scen_names = {"low_oxygen": "Low oxygen", "ammonia_spike": "Ammonia spike", "ph_drift": "pH drift"}
    c1, c2 = st.columns(2)
    scen = c1.selectbox("Incident to start", list(scen_names), format_func=lambda x: scen_names[x])
    sev = c2.slider("Severity", 0.6, 1.3, 1.0, 0.05)
    b1, b2 = st.columns(2)
    if b1.button(f"Start incident in {pond_name}", key="inc_start"):
        db.add_incident(con, int(pond["id"]), scen, sev)
        st.success("Incident queued. It starts within a few seconds.")
    if b2.button(f"End incident in {pond_name} (the farmer fixes it)", key="inc_end"):
        db.add_incident(con, int(pond["id"]), "clear", 1.0)
        st.info("Recovery queued.")

    @st.fragment(run_every=5)
    def live_panel():
        c = db.connect()
        hb = db.get_state(c, "stream_heartbeat")
        running = bool(hb) and (pd.Timestamp.now() - pd.Timestamp(hb)).total_seconds() < 30
        if running:
            st.success(f"Live stream is running (tick {db.get_state(c, 'stream_tick')}).")
        else:
            st.warning("The live stream is not running. In a second terminal (project folder, environment active) run "
                       "`python run_live.py --reset`, then come back here.")
        al = db.get_alerts(c, int(pond["id"]), 8)
        st.markdown(f"#### Latest alerts for {pond_name}")
        if al.empty:
            st.caption("No alerts yet.")
        else:
            st.dataframe(al[["ts", "level", "channel"]], width="stretch", hide_index=True)
    live_panel()
elif page == "AI agent":
    st.markdown("<p class='title'>AI agent</p>", unsafe_allow_html=True)
    key_ok = bool(cfg.get("GROQ_API_KEY"))
    st.caption("LLM: " + (f"Groq · {llm_mod.current_model()}" if key_ok
                          else "no API key found, so the rule-based fallback is used")
               + "   |   Telegram: " + ("connected" if notify.telegram_configured()
                                       else "not set up, alerts are only logged"))
    st.markdown("The agent reads the pond data, checks for sudden changes, forecasts the risk, explains it and "
                "looks up guidelines. Only for a Warning or Critical situation does it ask the LLM to write "
                "the message, and then it sends the alert.")
    c1, c2, c3 = st.columns(3)
    use_llm = c1.checkbox("Use LLM", value=key_ok)
    send = c2.checkbox("Send alert", value=True)
    force = c3.checkbox("Ignore cooldown", value=False)
    if st.button(f"Run agent for {pond_name}", key="run_agent"):
        with st.spinner("The agent is working..."):
            st.session_state["agent_res"] = agent_mod.run_agent(
                con, int(pond["id"]), get_bundle(_model_mtime()), use_llm=use_llm, send=send, force=force)
    res = st.session_state.get("agent_res")
    if res and res["pond_id"] == int(pond["id"]):
        act = res["action"]
        if act == "monitor":
            st.success("All clear. No LLM call and no alert were needed.")
        elif act == "alert_sent":
            (st.success if res["channel"] == "Telegram" else st.info)(f"Alert sent: {res['channel']}.")
        elif act == "alert_suppressed":
            st.warning("Alert not sent: a similar alert went out recently (cooldown). Tick 'Ignore cooldown' to resend.")
        elif act == "no_alert":
            st.info("The agent decided not to message the farmer yet.")
        elif act == "no_alert_recent":
            st.info("The agent recently held this Warning back, so it is not asking the LLM again yet.")
        elif act == "recovered":
            st.success(f"Recovery notice sent: {res['channel']}.")
        else:
            st.info("Dry run: nothing was sent.")
        if res["used_llm"]:
            st.caption("The explanation and steps were written by the LLM and checked by safety rules.")
        elif res["llm_error"]:
            st.warning(f"LLM not used: {res['llm_error']}. A rule-based message was used instead.")
        if res["message"]:
            msg_html = html.escape(res["message"]).replace("\n", "<br>")   # one HTML block: no markdown list spacing
            st.markdown(f"<div class='card'><h4>Message to the farmer</h4><div>{msg_html}</div></div>",
                        unsafe_allow_html=True)
        st.markdown("#### What the agent did")
        st.dataframe(pd.DataFrame(res["trace"])[["step", "name", "summary"]], width="stretch", hide_index=True)
    runs = db.get_agent_runs(con, int(pond["id"]))
    if not runs.empty:
        st.markdown("#### Recent agent runs")
        st.dataframe(runs[["ts", "level", "action", "used_llm"]], width="stretch", hide_index=True)
elif page == "Model performance":
    st.markdown("<p class='title'>Model performance</p>", unsafe_allow_html=True)
    mp = Path(__file__).parent / "reports" / "metrics.json"
    if not mp.exists():
        st.info("No results yet. Run `python train_model.py` in the terminal, then reload this page.")
    else:
        rep = json.loads(mp.read_text())
        st.caption(f"Task: forecast each pond's risk level {rep['horizon_minutes']} minutes ahead. "
                   f"{rep['n_runs']} simulated runs; the test ponds (25%) were never seen during training.")
        rows = []
        for key, name in [("baseline_persistence", "Baseline: risk stays the same"),
                          ("random_forest_forecast", "Random Forest"),
                          ("gradient_boosting_forecast", "Gradient Boosting")]:
            m = rep[key]; c = m["per_class"]["Critical"]; ld = m["lead"]
            rows.append({"Model": name, "Accuracy": round(m["accuracy"], 3), "Macro F1": round(m["macro_f1"], 3),
                         "Critical precision": round(c["precision"], 3), "Critical recall": round(c["recall"], 3),
                         "Median lead (min)": ld["median_lead_minutes"], "Missed incidents": ld["missed_incidents"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        rf = rep["random_forest_forecast"]
        cm = rf["confusion_matrix"]; names = rep["classes"]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Heatmap(z=cm, x=names, y=names, text=cm, texttemplate="%{text}",
                                       colorscale=[[0, "#FFFFFF"], [1, C["primary"]]], showscale=False))
            fig.update_layout(title="Random Forest confusion matrix", xaxis_title="Predicted", yaxis_title="Actual",
                              yaxis=dict(autorange="reversed"), height=360, margin=dict(l=10, r=10, t=50, b=10),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        with c2:
            tf = rep["top_features"][::-1]
            fig = go.Figure(go.Bar(x=[d["importance"] for d in tf], y=[d["feature"] for d in tf],
                                   orientation="h", marker_color=C["primary"]))
            fig.update_layout(title="Most important features", height=360, margin=dict(l=10, r=10, t=50, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        st.markdown("##### Noisy sensors (same trained model)")
        st.dataframe(pd.DataFrame([{"Noise level": f"{k}x typical", "Accuracy": round(v["accuracy"], 3),
                                    "Macro F1": round(v["macro_f1"], 3),
                                    "Critical recall": round(v["critical_recall"], 3)}
                                   for k, v in rep["noise_robustness"].items()]),
                     width="stretch", hide_index=True)
        ex = rep.get("explanations")
        if ex:
            st.markdown("##### Do the explanations name the right cause?")
            o = ex["occlusion"]
            def pct(v):
                return "n/a" if v is None else f"{v*100:.1f}%"
            rows = [{"Method": "Occlusion", "Forecast level": "Critical",
                     "Rows": o["critical_forecasts"]["rows"],
                     "Top driver = injected cause": pct(o["critical_forecasts"]["top_driver_matches_cause"])},
                    {"Method": "Occlusion", "Forecast level": "Warning or worse",
                     "Rows": o["warning_or_worse_forecasts"]["rows"],
                     "Top driver = injected cause": pct(o["warning_or_worse_forecasts"]["top_driver_matches_cause"])}]
            if ex.get("shap"):
                sh = ex["shap"]
                rows.append({"Method": "SHAP", "Forecast level": "Critical",
                             "Rows": sh["critical_forecasts"]["rows"],
                             "Top driver = injected cause": pct(sh["critical_forecasts"]["top_driver_matches_cause"])})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("Early Warning forecasts are often driven by ordinary daily swings (for example temperature), "
                       "not by the injected incident, so agreement is lower there by design.")
        st.info("Honest note: labels come from the species rules and the data is simulated, so these numbers show "
                "how well the model forecasts the rules, not real-farm accuracy. Validate on real sensor data later.")
else:
    st.markdown(f"<p class='title'>Species limits</p>", unsafe_allow_html=True)
    st.caption("Approximate placeholder values. Confirm against ICAR/CIFA or FAO guidance before reporting.")
    rows = []
    for sp, d in SPECIES_THRESHOLDS.items():
        rows.append({"Species": sp,
                     "pH (safe)": f"{d['ph']['ok'][0]}–{d['ph']['ok'][1]}",
                     "Temp °C (safe)": f"{d['temperature']['ok'][0]}–{d['temperature']['ok'][1]}",
                     "DO mg/L (safe ≥ / critical <)": f"{d['do']['ok_min']} / {d['do']['crit_below']}",
                     "Ammonia mg/L (safe ≤ / critical >)": f"{d['ammonia']['ok_max']} / {d['ammonia']['crit_above']}",
                     "Turbidity NTU (safe)": f"{d['turbidity']['ok'][0]}–{d['turbidity']['ok'][1]}"})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
