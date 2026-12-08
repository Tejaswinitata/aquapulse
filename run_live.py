"""Live mode: new readings stream in and the AI agent watches every pond automatically.

   python run_live.py --reset --demo      start from healthy ponds, scripted incidents (best for the review)
   python run_live.py                     continue the current data; start incidents from the dashboard
   python run_live.py --no-llm --no-send  practice run: no API calls, no Telegram messages
Stop with Ctrl+C. Open the dashboard in a second terminal:  streamlit run app.py
"""
import argparse
import time

import pandas as pd

from src import config, db, llm, model, notify
from src.live import DEMO_SCHEDULE, LiveRunner
from run_demo import seed

ap = argparse.ArgumentParser()
ap.add_argument("--interval", type=float, default=5, help="seconds between ticks (each tick = 10 simulated minutes)")
ap.add_argument("--ticks", type=int, default=0, help="stop after N ticks (0 = run until Ctrl+C)")
ap.add_argument("--reset", action="store_true", help="reseed all ponds as healthy before starting")
ap.add_argument("--demo", action="store_true", help="scripted incidents: Pond 1 low oxygen, then Pond 3 ammonia")
ap.add_argument("--no-llm", action="store_true")
ap.add_argument("--no-send", action="store_true")
ap.add_argument("--ramp", type=int, default=30, help="steps for an incident to build up")
ap.add_argument("--hold", type=int, default=12, help="steps an incident stays at its worst")
ap.add_argument("--recover", type=int, default=24, help="steps to recover after it")
a = ap.parse_args()

con = db.connect()
bundle = model.load_bundle()
if bundle is None:
    raise SystemExit("No trained model found. Run:  python train_model.py")
if a.reset or db.get_ponds(con).empty:
    seed(con, healthy=True, verbose=False)
    print("Ponds reset to healthy.")
runner = LiveRunner(con, bundle, use_llm=not a.no_llm, send=not a.no_send, schedule=DEMO_SCHEDULE if a.demo else None,
                    stream_kwargs=dict(ramp_steps=a.ramp, hold_steps=a.hold, recover_steps=a.recover))

key = bool(config.get("GROQ_API_KEY")) and not a.no_llm
print(f"LLM: {'Groq / ' + llm.current_model() if key else 'off (rule-based messages)'} | "
      f"Telegram: {'connected' if notify.telegram_configured() and not a.no_send else 'not used (alerts only logged)'} | "
      f"daily LLM budget: {config.get('MAX_LLM_CALLS_PER_DAY', 100)} | one tick every {a.interval:g}s")
print("Watching all ponds. Press Ctrl+C to stop.\n")

last = {}
try:
    while True:
        results = runner.tick()
        stamp = pd.Timestamp.now().strftime("%H:%M:%S")
        for r in results:
            key_now = (r["level"], r["action"])
            quiet = r["action"] in ("monitor", "alert_suppressed", "no_alert_recent")
            if r["action"] == "error":
                print(f"[{stamp}] tick {runner.tick_no} · {r['pond']} · ERROR {r['error']}")
            elif last.get(r["pond_id"]) != key_now or not quiet:
                f = r["facts"]
                fc = (f.get("forecast") or {}).get("class", "-")
                extra = (f" via {r['channel']}" if r.get("channel") else "") + (" [LLM]" if r["used_llm"] else "")
                print(f"[{stamp}] tick {runner.tick_no} · {r['pond']} ({r['species']}) · now {f.get('risk_now', '?')} · "
                      f"forecast {fc} · {r['action']}{extra}")
            last[r["pond_id"]] = key_now
        if runner.tick_no % 12 == 0:
            print(f"[{stamp}] tick {runner.tick_no} · all ponds: " +
                  ", ".join(f"{r['pond']} {r['level']}" for r in results))
        if a.ticks and runner.tick_no >= a.ticks:
            break
        time.sleep(a.interval)
except KeyboardInterrupt:
    print("\nStopped.")
