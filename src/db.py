"""SQLite storage: ponds, readings, alerts, farmer feedback."""
import os
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(os.environ.get("AQUAPULSE_DB") or Path(__file__).resolve().parent.parent / "data" / "aquapulse.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS ponds (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE, species TEXT
);
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id INTEGER, ts TEXT,
    ph REAL, temperature REAL, do REAL, ammonia REAL, turbidity REAL
);
CREATE INDEX IF NOT EXISTS idx_readings ON readings(pond_id, ts);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id INTEGER, ts TEXT, level TEXT, channel TEXT, message TEXT
);
CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id INTEGER, ts TEXT, level TEXT, action TEXT, used_llm INTEGER, summary TEXT, trace TEXT
);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id INTEGER, scenario TEXT, severity REAL, created TEXT, status TEXT DEFAULT 'pending'
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pond_id INTEGER, ts TEXT, helpful INTEGER, note TEXT
);
"""


def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False, timeout=30)
    con.executescript(SCHEMA)
    return con


def add_pond(con, name, species):
    con.execute("INSERT OR IGNORE INTO ponds(name, species) VALUES (?,?)", (name, species))
    con.commit()
    return con.execute("SELECT id FROM ponds WHERE name=?", (name,)).fetchone()[0]


def insert_readings(con, pond_id, df):
    df = df.copy()
    df["pond_id"] = pond_id
    df["ts"] = pd.to_datetime(df["ts"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df[["pond_id", "ts", "ph", "temperature", "do", "ammonia", "turbidity"]].to_sql(
        "readings", con, if_exists="append", index=False)


def get_ponds(con):
    return pd.read_sql("SELECT * FROM ponds ORDER BY id", con)


def get_readings(con, pond_id, since=None, limit=None):
    """Readings of one pond, oldest first. `limit` keeps only the newest N rows (fast for long live runs)."""
    inner = "SELECT ts, ph, temperature, do, ammonia, turbidity FROM readings WHERE pond_id=?"
    args = [pond_id]
    if since is not None:
        inner += " AND ts >= ?"
        args.append(pd.to_datetime(since).strftime("%Y-%m-%d %H:%M:%S"))
    if limit:
        q = f"SELECT * FROM ({inner} ORDER BY ts DESC LIMIT ?) ORDER BY ts"
        args.append(int(limit))
    else:
        q = inner + " ORDER BY ts"
    df = pd.read_sql(q, con, params=args)
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def log_alert(con, pond_id, level, channel, message):
    con.execute("INSERT INTO alerts(pond_id, ts, level, channel, message) VALUES (?,?,?,?,?)",
                (pond_id, pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), level, channel, message))
    con.commit()


def get_alerts(con, pond_id, limit=20):
    return pd.read_sql("SELECT ts, level, channel, message FROM alerts WHERE pond_id=? "
                       "ORDER BY ts DESC, id DESC LIMIT ?", con, params=[pond_id, limit])


def save_feedback(con, pond_id, helpful, note=""):
    con.execute("INSERT INTO feedback(pond_id, ts, helpful, note) VALUES (?,?,?,?)",
                (pond_id, pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), int(helpful), note))
    con.commit()


def log_agent_run(con, pond_id, level, action, used_llm, summary, trace_json):
    con.execute("INSERT INTO agent_runs(pond_id, ts, level, action, used_llm, summary, trace) VALUES (?,?,?,?,?,?,?)",
                (pond_id, pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), level, action, int(used_llm),
                 summary, trace_json))
    con.commit()


def get_agent_runs(con, pond_id, limit=10):
    return pd.read_sql("SELECT ts, level, action, used_llm, summary FROM agent_runs WHERE pond_id=? "
                       "ORDER BY ts DESC, id DESC LIMIT ?", con, params=[pond_id, limit])


# ---- live demo plumbing -------------------------------------------------
def add_incident(con, pond_id, scenario, severity=1.0):
    """Queue an incident for the live stream. scenario 'clear' = the farmer fixes the problem."""
    con.execute("INSERT INTO incidents(pond_id, scenario, severity, created) VALUES (?,?,?,?)",
                (int(pond_id), scenario, float(severity), pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")))
    con.commit()


def pop_pending_incidents(con):
    rows = con.execute("SELECT id, pond_id, scenario, severity FROM incidents WHERE status='pending' ORDER BY id").fetchall()
    if rows:
        con.executemany("UPDATE incidents SET status='done' WHERE id=?", [(r[0],) for r in rows])
        con.commit()
    return [{"id": r[0], "pond_id": r[1], "scenario": r[2], "severity": r[3]} for r in rows]


def set_state(con, key, value):
    con.execute("INSERT INTO state(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)))
    con.commit()


def get_state(con, key, default=None):
    row = con.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


# ---- agent memory ---------------------------------------------------------
def get_last_run(con, pond_id, actions):
    """Newest agent run of this pond whose action is in `actions`: (ts, level, action) or None."""
    marks = ",".join("?" * len(actions))
    return con.execute(f"SELECT ts, level, action FROM agent_runs WHERE pond_id=? AND action IN ({marks}) "
                       "ORDER BY id DESC LIMIT 1", [pond_id, *actions]).fetchone()


def count_llm_calls_since(con, since):
    return con.execute("SELECT COUNT(*) FROM agent_runs WHERE used_llm=1 AND ts>=?",
                       (pd.to_datetime(since).strftime("%Y-%m-%d %H:%M:%S"),)).fetchone()[0]
