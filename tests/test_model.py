import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src import simulator
from src.dataset import make_runs, runs_to_frame, feature_columns, HORIZON, build_features
from src.model import predict_latest, metrics

_runs = make_runs(n_per_combo=6, seed=5)
_frame = runs_to_frame(_runs)


def _bundle():
    feats = feature_columns(_frame)
    m = RandomForestClassifier(n_estimators=40, random_state=0, n_jobs=-1).fit(_frame[feats], _frame["risk_next"])
    return {"model": m, "features": feats, "horizon_min": 30}


def test_no_nan_and_labels_valid():
    assert not _frame.isna().any().any()
    assert set(_frame["risk_next"]) <= {0, 1, 2}


def test_next_label_is_the_future_risk_of_same_run():
    r = _runs[0]
    g = _frame[_frame["run_id"] == r["run_id"]].sort_values("ts")
    assert np.array_equal(g["risk_now"].values[HORIZON:], g["risk_next"].values[:-HORIZON])


def test_features_use_only_past_values():
    df = simulator.generate("Catla", 24, 10, "low_oxygen", seed=1)
    full = build_features(df, "Catla")
    cut = build_features(df.iloc[:100], "Catla")
    assert np.allclose(full.iloc[99].fillna(0), cut.iloc[99].fillna(0))


def test_predict_latest_flags_incident_not_healthy():
    b = _bundle()
    bad = simulator.generate("Catla", 24, 10, "low_oxygen", seed=3)
    good = simulator.generate("Catla", 24, 10, "normal", seed=3)
    assert predict_latest(b, bad, "Catla")[0] in ("Warning", "Critical")
    assert predict_latest(b, good, "Catla")[0] == "OK"
    assert predict_latest(b, bad.head(3), "Catla") is None   # not enough history


def test_metrics_shape():
    m = metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert abs(m["accuracy"] - 0.75) < 1e-9 and len(m["confusion_matrix"]) == 3
