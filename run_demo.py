"""Seed the database with 3 ponds (one per species), each with a different scenario.
   python run_demo.py              ponds already in trouble (static snapshot)
   python run_demo.py --healthy    all ponds healthy: use this before `python run_live.py`
"""
import argparse

from src import db, simulator
from src.cleaning import clean

PONDS = [("Pond 1", "Common carp", "low_oxygen", 1.25),
         ("Pond 2", "Catla", "normal", 1.0),
         ("Pond 3", "Murrel", "ammonia_spike", 1.0)]


def seed(con, healthy=False, verbose=True):
    con.executescript("DELETE FROM readings; DELETE FROM ponds; DELETE FROM alerts; DELETE FROM agent_runs; "
                      "DELETE FROM incidents; DELETE FROM state;")
    for i, (name, species, scenario, severity) in enumerate(PONDS):
        scenario = "normal" if healthy else scenario
        pid = db.add_pond(con, name, species)
        raw = simulator.inject_faults(simulator.generate(species, 24, 10, scenario, seed=i, severity=severity),
                                      rate=0.01, seed=i)
        cleaned, rep = clean(raw)
        db.insert_readings(con, pid, cleaned)
        if verbose:
            print(f"{name} ({species}, {scenario}): {len(cleaned)} rows | cleaning: {rep}")
    if verbose:
        print("Database ready:", db.DB_PATH)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--healthy", action="store_true")
    seed(db.connect(), healthy=ap.parse_args().healthy)
