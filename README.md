# AquaPulse AI

**Agentic AI for intelligent aquaculture management.**
AquaPulse AI watches fish-pond water quality, forecasts risk 30 minutes ahead, explains *why* a pond is at risk, and sends a plain-language alert with clear actions to the farmer on Telegram.

> Smart Farms. Healthy Waters.

**Live demo: https://aquapulse-ai.streamlit.app/**

The demo runs on Streamlit Community Cloud. The first load can take a minute or two (the model is trained on startup), and the app goes to sleep when nobody has visited for a while, so wake it with the button if you see the sleep page. The hosted demo uses simulated data and rule-based alert messages. Telegram alerts, the Groq-written messages and live streaming mode need your own keys and run locally (see [Getting started](#getting-started)).

![Live status, Pond 1](assets/live-status-1.png)

---

## About the project

### The problem

Fish in a pond depend on water quality. Dissolved oxygen can fall or ammonia can rise within a few hours, often overnight, and by the time a farmer notices, fish may already be stressed or lost. Checking ponds by hand is infrequent, and raw sensor numbers (pH, temperature, oxygen, ammonia, turbidity) are hard to interpret without expertise. Different species also tolerate different ranges, so one fixed threshold does not fit every pond.

### The solution

AquaPulse AI is a monitoring system that turns pond sensor readings into early, understandable warnings:

1. It **watches every pond** and checks each reading against the safe ranges for that pond's species.
2. It **forecasts the risk 30 minutes ahead** with a machine learning model, so the farmer gets a warning before the situation becomes critical.
3. It **explains why**, by showing which parameter is driving the risk.
4. An **AI agent** decides what to do, asks an LLM to write a short plain-language message, and **sends it to the farmer on Telegram** with clear steps ("Switch on the aerator now", "Stop feeding for 6 hours").

The system is built with cost in mind: healthy ponds cost no LLM calls. The LLM is used only for Warning or Critical situations, with a cooldown between alerts and a daily cap on calls.

### Example: a low-oxygen incident

1. Dissolved oxygen in Pond 1 (Common carp) starts falling during the night.
2. The model forecasts **Critical** for the next 30 minutes (86% confidence), and the dashboard explains that dissolved oxygen is low and falling.
3. The agent sends a Telegram alert: *"CRITICAL: low dissolved oxygen. Switch on the aerator now. Stop feeding for the next 6 hours. Re-check oxygen in 1 hour."*
4. When the readings return to the safe range, a **Recovered** message is sent.

### Highlights

- **End to end:** data simulation, cleaning, storage, forecasting, explanation, agent, alerts and a dashboard in one project.
- **Honest evaluation:** the model is tested on simulated ponds it never saw in training, compared with a simple "risk stays the same" baseline, and checked under noisy sensors.
- **Explainable:** every forecast comes with the reason behind it.
- **Practical engineering:** keys are kept in `.env`, LLM and alert limits protect cost, and the agent falls back to rule-based messages if the LLM is unavailable.

> **Note:** the data is simulated and the species limits are placeholder values. See [Limitations](#limitations).

---

## Features

- **Species-aware monitoring** for Common carp, Catla and Murrel, each with its own safe ranges for pH, temperature, dissolved oxygen, ammonia and turbidity.
- **Pond simulator** with daily cycles, incidents (low oxygen, ammonia spike, pH drift) and injected sensor faults.
- **Data cleaning**: impossible readings become missing values and are filled by time interpolation.
- **Rule-based status and anomaly detection**: OK / Warning / Critical per parameter, an overall risk level, and sudden-change detection.
- **Risk forecasting model**: predicts each pond's risk level 30 minutes ahead and is compared with a "risk stays the same" baseline.
- **Explanations**: the "Why this risk?" card shows which parameter pushes the forecast (SHAP if installed, otherwise occlusion).
- **AI agent** (observe, reason, act): reads the data, checks for sudden changes, forecasts risk, looks up guideline passages (RAG over `knowledge/*.md`), and asks the LLM to write the message **only** for Warning or Critical situations.
- **Telegram alerts**: Warning, Critical and Recovered messages with "Do now" steps.
- **Live mode**: new readings stream in and the agent watches every pond automatically.
- **Cost and safety limits**: alert cooldown, a daily cap on LLM calls, and a pause after LLM errors. Healthy ponds cost no LLM calls.
- **Streamlit dashboard** with 7 pages.

---

## Screenshots

### Live status

Pond 1 (Common carp) during a low-oxygen incident: Critical banner, parameter cards, model forecast, explanation, recommendation and the alert that was sent.

![Live status, Pond 1 (top)](assets/live-status-1.png)
![Live status, Pond 1 (bottom)](assets/live-status-2.png)

Pond 2 (Catla) and Pond 3 (Murrel) while healthy:

![Live status, Pond 2 (top)](assets/live-status1-pond2.png)
![Live status, Pond 2 (bottom)](assets/live-status-pond2.png)
![Live status, Pond 3 (top)](assets/live-status-pond3.png)
![Live status, Pond 3 (bottom)](assets/live-status2-pond3.png)

### Live demo

Start or end an incident in any pond and watch the agent react.

![Live demo](assets/live-demo.png)

### AI agent

Run the agent on a pond, with options to use the LLM, send the alert, or ignore the cooldown.

![AI agent](assets/ai-agent.png)

### Telegram alerts

![Telegram alerts](assets/telegram-alerts.png)
![Telegram alerts, with recovery message](assets/telegram-alerts2.png)

### History and trends

![History, pH, temperature and dissolved oxygen](assets/history1.png)
![History, ammonia and turbidity](assets/history2.png)

### Alerts log

![Alerts log](assets/alerts-log.png)

### Species limits

![Species limits](assets/species-limits.png)

### Model performance

![Model performance](assets/model-performance1.png)
![Model performance, noisy sensors and explanation check](assets/model-performance2.png)

---

## How it works

```
simulator / live stream
        |
        v
  cleaning  -->  SQLite  -->  monitoring (rules + anomaly detection)
                                   |
                                   v
                      risk model (30 min ahead) + explanations
                                   |
                                   v
              AI agent: observe -> reason -> act
        (tools, guideline lookup, LLM message only for Warning/Critical)
                                   |
                       +-----------+-----------+
                       v                       v
                Telegram alert           Streamlit dashboard
```

### Model results

The task is to forecast each pond's risk level 30 minutes ahead. The data is 480 simulated runs (3 species x 4 scenarios x 40). The test ponds (25%) were never seen during training.

| Model | Accuracy | Macro F1 | Critical precision | Critical recall | Median lead (min) | Missed incidents |
|---|---|---|---|---|---|---|
| Baseline: risk stays the same | 0.968 | 0.907 | 1.000 | 0.820 | 0 | 0 |
| Random Forest | 0.970 | 0.938 | 0.966 | 0.975 | 30 | 0 |
| Gradient Boosting | 0.971 | 0.941 | 0.966 | 0.973 | 30 | 0 |

The main gain over the baseline is in **Critical recall** (0.82 to 0.975) and in **early warning** (a median of 30 minutes ahead instead of none).

With noisier sensors, using the same trained model:

| Noise level | Accuracy | Macro F1 | Critical recall |
|---|---|---|---|
| 0.5x typical | 0.960 | 0.916 | 0.951 |
| 1.0x typical | 0.923 | 0.856 | 0.927 |
| 2.0x typical | 0.817 | 0.737 | 0.889 |

Explanation check: for Critical forecasts, the top driver matched the injected cause in 100% of 639 rows (92% of 2,436 rows for Warning or worse).

---

## Tech stack

- Python, pandas, NumPy
- scikit-learn (Random Forest, Gradient Boosting)
- SHAP (optional) or occlusion for explanations
- Streamlit and Plotly for the dashboard
- SQLite for storage
- Groq LLM API for alert messages
- Telegram Bot API for notifications
- LangGraph (optional) for the agent graph

---

## Project structure

```
app.py               Streamlit dashboard
run_demo.py          seeds the database with 3 ponds (one per species)
train_model.py       trains and evaluates the risk model
run_agent.py         runs the AI agent from the terminal
run_live.py          live mode: streaming readings + automatic agent
get_chat_id.py       helper to find your Telegram chat id
list_models.py       lists valid Groq model names
src/
  thresholds.py      species-specific safe ranges
  simulator.py       daily cycles, incidents, fault injection, live stream
  cleaning.py        data cleaning and interpolation
  db.py              ponds, readings, alerts, feedback
  monitoring.py      status, overall risk, anomaly detection, recommendations
  dataset.py         builds training data from simulator runs (split by run)
  model.py           risk forecasting model and metrics
  explain.py         SHAP / occlusion explanations
  agent.py           observe -> reason -> act
  tools.py           agent tools
  llm.py             Groq client with limits and fallback
  notify.py          Telegram alerts
  rag.py             guideline lookup over knowledge/*.md
  live.py            live runner
knowledge/           guideline passages used by the agent
tests/               automated tests
assets/              README screenshots
```

---

## Getting started

### 1. Clone and install

```powershell
git clone https://github.com/Tejaswinitata/aquapulse.git
cd aquapulse
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Optional extras: `pip install shap langgraph`

### 2. Add your keys

Copy `.env.example` to `.env` and fill in your values:

```powershell
copy .env.example .env         # macOS/Linux: cp .env.example .env
```

| Variable | Needed for |
|---|---|
| `GROQ_API_KEY` | LLM-written alert messages (get a key at console.groq.com) |
| `GROQ_MODEL` | model name, default `openai/gpt-oss-120b`. Run `python list_models.py` to see valid names |
| `TELEGRAM_BOT_TOKEN` | Telegram alerts (create a bot with @BotFather) |
| `TELEGRAM_CHAT_ID` | where alerts are sent (see below) |

Never commit `.env`. It is already listed in `.gitignore`. Without a Groq key the agent falls back to rule-based messages, and without Telegram alerts are only logged.

**Find your Telegram chat id:** open your bot in Telegram, press **Start**, send `hi`, then run:

```powershell
python get_chat_id.py
```

Use the id of the account that should receive the alerts.

### 3. Create the data and train the model

```powershell
python run_demo.py
python train_model.py          # about 1 minute
```

The trained model, database and reports are generated locally and are not stored in the repo.

### 4. Start the dashboard

```powershell
streamlit run app.py
```

Open http://localhost:8501.

---

## Using it

**Run the agent once**

```powershell
python run_agent.py --no-llm --no-send   # dry run, rules only
python run_agent.py                      # real run: LLM + Telegram alert
python run_agent.py --force              # ignore the alert cooldown
```

**Live mode** (use two terminals)

```powershell
python run_demo.py --healthy
python run_live.py --reset --demo --interval 3 --ramp 15 --hold 6 --recover 12
```

```powershell
streamlit run app.py
```

Each tick is 10 simulated minutes. An incident produces Warning, then Critical, then Recovered messages. Stop with `Ctrl+C`.

**Tests**

```powershell
python -m pytest tests
```

---

## Limitations

- **The data is simulated.** The labels come from the species rules, so the metrics show how well the model forecasts those rules, not real-farm accuracy. Validate on real sensor data before relying on it.
- **Species limits are placeholders.** The values for Common carp, Catla and Murrel are approximate. Confirm them against ICAR, CIFA or FAO guidance before using this for real decisions.
- Early Warning forecasts are often driven by ordinary daily swings (for example temperature), so agreement with the injected cause is lower there by design.

---

## Author

Built by Tejaswini Tata ([@Tejaswinitata](https://github.com/Tejaswinitata)).
