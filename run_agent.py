"""Run the AI agent from the terminal.
   python run_agent.py                 all ponds
   python run_agent.py --pond 1        one pond
   python run_agent.py --no-llm        rule-based message only (no API call)
   python run_agent.py --no-send       dry run: nothing is sent or logged as an alert
   python run_agent.py --force         ignore the 60-minute cooldown
"""
import argparse

from src import agent, config, db, llm, model, notify

ap = argparse.ArgumentParser()
ap.add_argument("--pond", type=int)
ap.add_argument("--no-llm", action="store_true")
ap.add_argument("--no-send", action="store_true")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

con = db.connect()
bundle = model.load_bundle()
key = bool(config.get("GROQ_API_KEY"))
print(f"LLM: {'Groq / ' + llm.current_model() if key else 'no key found (rule-based fallback)'}"
      f" | Telegram: {'connected' if notify.telegram_configured() else 'not set up (alerts are only logged)'}")
for _, p in db.get_ponds(con).iterrows():
    if a.pond and int(p["id"]) != a.pond:
        continue
    r = agent.run_agent(con, int(p["id"]), bundle, use_llm=not a.no_llm, send=not a.no_send, force=a.force)
    print(f"\n=== {r['pond']} · {r['species']} | level {r['level']} | {r['action']} | LLM used: {r['used_llm']}"
          + (f" | LLM problem: {r['llm_error']}" if r["llm_error"] else ""))
    for t in r["trace"]:
        print(f"   {t['step']}. {t['name']}: {t['summary']}")
    if r["message"]:
        print("\n" + r["message"])
