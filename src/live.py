"""Live mode: every tick, each pond gets a NEW reading and the agent watches every pond.

    stream (PondStream)  ->  readings table  ->  agent (observe -> reason -> act)  ->  Telegram

The agent only spends an LLM call when a pond is Warning/Critical and no recent alert/hold exists,
so healthy ponds cost nothing and an ongoing incident costs one call per cooldown period."""
import pandas as pd

from . import agent, db
from .simulator import PARAM_NAMES, PondStream

# tick -> [(pond position, scenario, severity)]   used by `python run_live.py --demo`
DEMO_SCHEDULE = {8: [(0, "low_oxygen", 1.25)], 30: [(2, "ammonia_spike", 1.0)]}


class LiveRunner:
    def __init__(self, con, bundle, use_llm=True, send=True, seed=0, schedule=None, stream_kwargs=None):
        self.con, self.bundle, self.use_llm, self.send = con, bundle, use_llm, send
        ponds = db.get_ponds(con)
        if ponds.empty:
            raise RuntimeError("no ponds in the database: run `python run_demo.py --healthy` first")
        self.pond_ids = [int(i) for i in ponds["id"]]
        self.names = {int(r["id"]): (r["name"], r["species"]) for _, r in ponds.iterrows()}
        self.streams = {}
        for pid in self.pond_ids:
            last = db.get_readings(con, pid, limit=1)
            if last.empty:
                raise RuntimeError(f"pond {pid} has no readings to continue from")
            row = last.iloc[-1]
            self.streams[pid] = PondStream(self.names[pid][1], row[PARAM_NAMES], row["ts"], seed=seed + pid,
                                           **(stream_kwargs or {}))
        self.schedule = schedule or {}
        self.tick_no = 0

    def tick(self, now=None):
        """Advance one step. Returns one agent result per pond."""
        self.tick_no += 1
        for inc in db.pop_pending_incidents(self.con):                  # buttons on the dashboard
            st = self.streams.get(inc["pond_id"])
            if st is None:
                continue
            st.end_incident() if inc["scenario"] == "clear" else st.start_incident(inc["scenario"], inc["severity"])
        for pos, scenario, severity in self.schedule.get(self.tick_no, []):   # scripted demo incidents
            self.streams[self.pond_ids[pos]].start_incident(scenario, severity)
        for pid, st in self.streams.items():
            db.insert_readings(self.con, pid, pd.DataFrame([st.next()]))
        results = []
        for pid in self.pond_ids:
            try:
                results.append(agent.run_agent(self.con, pid, self.bundle, use_llm=self.use_llm, send=self.send,
                                               now=now, log="events"))
            except Exception as e:             # one bad pond must never stop the watch loop
                name, species = self.names[pid]
                results.append({"pond_id": pid, "pond": name, "species": species, "level": "?", "action": "error",
                                "error": f"{type(e).__name__}: {e}", "used_llm": False, "llm_error": None,
                                "message": None, "channel": None, "trace": [], "facts": {}})
        db.set_state(self.con, "stream_tick", self.tick_no)
        db.set_state(self.con, "stream_heartbeat", pd.Timestamp.now().isoformat())
        return results
