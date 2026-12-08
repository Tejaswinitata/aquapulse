import numpy as np
from src import simulator
from src.cleaning import clean
from src.monitoring import (param_status, label_dataframe, detect_anomalies,
                            recommend, overall_risk, row_statuses)


def test_thresholds():
    assert param_status("Catla", "do", 6.0) == "OK"
    assert param_status("Catla", "do", 4.0) == "Warning"
    assert param_status("Catla", "do", 2.8) == "Critical"
    assert param_status("Murrel", "do", 2.0) == "Warning"    # air-breather: tolerates low oxygen
    assert param_status("Catla", "do", 2.0) == "Critical"     # same oxygen is critical for catla
    assert param_status("Catla", "ammonia", 0.04) == "Warning"
    assert param_status("Catla", "ammonia", 0.08) == "Critical"
    assert param_status("Catla", "ph", 7.2) == "OK"


def test_cleaning_removes_impossible_and_fills_missing():
    raw = simulator.inject_faults(simulator.generate("Catla", 24, 10, seed=1), rate=0.03, seed=1)
    assert (raw["ph"] == 50).any() and raw.isna().any().any()
    c, rep = clean(raw)
    assert c.isna().sum().sum() == 0 and c["ph"].max() < 14 and rep["impossible"] > 0


def test_normal_pond_mostly_ok_incident_goes_critical():
    n = label_dataframe(simulator.generate("Catla", 24, 10, "normal", seed=0), "Catla")
    assert (n["risk"] == "Critical").mean() < 0.02
    inc = label_dataframe(simulator.generate("Catla", 24, 10, "low_oxygen", seed=0), "Catla")
    assert inc["risk"].iloc[-1] == "Critical" and inc["do_status"].iloc[-1] == "Critical"


def test_anomaly_detection_and_recommendation():
    df = simulator.generate("Catla", 24, 10, "low_oxygen", seed=0)
    an = detect_anomalies(df)
    assert "do" in an
    steps, why = recommend("Catla", df.iloc[-1], an)
    assert any("aerator" in s.lower() for s in steps) and "oxygen" in why
    ok = simulator.generate("Catla", 24, 10, "normal", seed=0)
    assert "do" not in detect_anomalies(ok)


def test_common_carp_is_hardier_than_catla_but_less_than_murrel():
    assert param_status("Common carp", "do", 3.0) == "Warning" and param_status("Catla", "do", 3.0) == "Critical"
    assert param_status("Common carp", "do", 1.8) == "Critical" and param_status("Murrel", "do", 1.8) == "Warning"
    assert param_status("Common carp", "ph", 8.8) == "OK" and param_status("Catla", "ph", 8.8) == "Warning"
    assert param_status("Common carp", "temperature", 27) == "OK" and param_status("Common carp", "ammonia", 0.05) == "Warning"
    assert param_status("Common carp", "turbidity", 60) == "OK" and param_status("Catla", "turbidity", 60) == "Warning"


def test_common_carp_simulation_is_healthy_when_normal_and_critical_in_the_demo_incident():
    from src.monitoring import overall_risk, row_statuses
    crit = sum(overall_risk(row_statuses("Common carp", simulator.generate("Common carp", 24, 10, "normal", seed=s, jitter=0.06).iloc[-1])) == "Critical" for s in range(100))
    assert crit == 0
    d = simulator.generate("Common carp", 24, 10, "low_oxygen", seed=0, severity=1.25)
    assert overall_risk(row_statuses("Common carp", d.iloc[-1])) == "Critical"


def test_recommendations_merge_duplicates_and_keep_the_key_actions():
    import pandas as pd
    from src.monitoring import recommend
    both = pd.Series(dict(ph=7.6, temperature=30.0, do=2.5, ammonia=0.13, turbidity=40))      # Murrel: ammonia Critical, oxygen Warning
    steps, why = recommend("Murrel", both)
    assert steps == ["Stop feeding for the next 6 hours.", "Change part of the water (about 20–30%).", "Switch on the aerator now.",
                     "Several readings are off together: inspect the fish for disease or stress.",
                     "Re-check oxygen and ammonia in 1 hour; if still not safe, change part of the water."]
    assert sum("feeding" in s.lower() for s in steps) == 1 and "ammonia" in why and "oxygen" in why
    oxy = pd.Series(dict(ph=7.6, temperature=30.0, do=1.0, ammonia=0.01, turbidity=40))
    assert recommend("Murrel", oxy)[0] == ["Switch on the aerator now.", "Stop feeding for the next 6 hours.",
                                           "Re-check oxygen in 1 hour; if still low, change part of the water."]
    amm = pd.Series(dict(ph=7.6, temperature=30.0, do=5.0, ammonia=0.13, turbidity=40))
    assert recommend("Murrel", amm)[0] == ["Stop or reduce feeding.", "Change part of the water (about 20–30%).",
                                           "Re-check ammonia in 1 hour; if still high, change more water."]
    ok = pd.Series(dict(ph=7.6, temperature=30.0, do=5.0, ammonia=0.01, turbidity=40))
    assert recommend("Murrel", ok)[0] == ["No action needed. Keep monitoring."]
