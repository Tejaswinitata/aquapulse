# AquaPulse AI: Agentic AI for Intelligent Aquaculture Management

Phases 1–6:  species thresholds (Common carp, Catla, Murrel), simulator, SQLite, cleaning,
rule-based monitoring + anomaly detection, rule-based recommendations, themed Streamlit dashboard.

## Run (on your laptop)
    pip install -r requirements.txt
    python run_demo.py          # creates data/aquapulse.db with 3 ponds (one per species)
    python train_model.py       # trains + evaluates the risk model (about 1 minute)
    pip install shap            # optional: SHAP explanations (occlusion fallback is used otherwise)
    streamlit run app.py        # open the dashboard
    python -m pytest tests      # optional

## Structure
    src/thresholds.py   species-specific safe ranges (PLACEHOLDERS: verify with ICAR/CIFA/FAO)
    src/simulator.py    daily cycles + incidents (low_oxygen, ammonia_spike, ph_drift) + fault injection
    src/cleaning.py     impossible readings -> NaN -> time interpolation
    src/db.py           ponds, readings, alerts, feedback
    src/monitoring.py   status per parameter, overall risk, anomaly detection, recommendations
    src/theme.py        colour palette (estimated from the design mock-ups)
    src/dataset.py      builds labelled training data from many simulator runs (split BY RUN)
    src/model.py        Random Forest forecaster, metrics, lead-time report, predict_latest()
    src/explain.py      explanations: SHAP (if installed) or occlusion; per-parameter drivers + plain-language text
    train_model.py      trains/evaluates, saves models/risk_model.joblib + reports/metrics.json
    app.py              Streamlit dashboard

## Next phases
    3  DONE: risk model forecasting risk 30 min ahead, compared with a 'same as now' baseline
    4  DONE: model explanations (SHAP or occlusion) drive the "Why this risk?" card
    5  LangGraph agent (few LLM calls), Telegram alerts, optional RAG

## Phase 5: AI agent (Groq + Telegram)
    1. copy .env.example to .env and paste your Groq key after GROQ_API_KEY=   (never share .env)
    2. python run_agent.py --no-llm --no-send     # dry run with rules only
       python run_agent.py                        # real run (LLM + alert)
    3. dashboard page "AI agent" does the same with a button
    python list_models.py                         # shows valid GROQ_MODEL names
Files: src/agent.py (observe -> reason -> act), src/tools.py (6 tools), src/llm.py, src/notify.py,
       src/rag.py + knowledge/*.md (guideline passages; replace with ICAR-CIFA/FAO excerpts)

## Live mode (streaming + automatic agent)
    python run_live.py --reset --demo --interval 3 --ramp 15 --hold 6 --recover 12
    streamlit run app.py          # second terminal; pages "Live status" (auto-refresh) and "Live demo"
New readings arrive every tick (= 10 simulated minutes). The agent watches every pond; an incident gives
Warning -> Critical -> Recovered messages. Healthy ponds cost no LLM calls; the LLM is asked at most once per
cooldown, at most MAX_LLM_CALLS_PER_DAY times a day, and is paused for a few minutes after an error.
Files: src/live.py (LiveRunner), src/simulator.py (PondStream), run_live.py.
