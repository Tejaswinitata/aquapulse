import sys, types
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src import simulator, explain
from src.dataset import make_runs, runs_to_frame, feature_columns
from src.thresholds import PARAMS

_runs = make_runs(n_per_combo=10, seed=11)
_frame = runs_to_frame(_runs)
_feats = feature_columns(_frame)
_model = RandomForestClassifier(n_estimators=60, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(
    _frame[_feats], _frame["risk_next"])
_bundle = {"model": _model, "features": _feats, "horizon_min": 30}


def test_top_driver_matches_injected_cause():
    for scenario, expected, sp in [("low_oxygen", "do", "Catla"), ("ammonia_spike", "ammonia", "Murrel"),
                                   ("ph_drift", "ph", "Catla")]:
        df = simulator.generate(sp, 24, 10, scenario, seed=21)
        e = explain.explain_latest(_bundle, df, sp, method="occlusion")
        assert e["target"] in ("Warning", "Critical"), (scenario, e)
        assert e["top"] == expected, (scenario, e["scores"])
        assert "mainly because" in e["text"]


def test_healthy_pond_has_no_drivers():
    e = explain.explain_latest(_bundle, simulator.generate("Catla", 24, 10, "normal", seed=2), "Catla", method="occlusion")
    assert e["target"] == "OK" and e["top"] is None


def test_not_enough_history_returns_none():
    assert explain.explain_latest(_bundle, simulator.generate("Catla", 24, 10, "normal", seed=1).head(4), "Catla") is None


def test_driver_text_wording():
    df = simulator.generate("Catla", 24, 10, "low_oxygen", seed=3)
    assert explain.driver_text("Catla", "do", df) == "dissolved oxygen is low and falling"
    df2 = simulator.generate("Murrel", 24, 10, "ammonia_spike", seed=3)
    assert explain.driver_text("Murrel", "ammonia", df2) == "ammonia is high and rising"


def _fake_shap(new_format):
    """Stand-in for the shap package: gives class 2 a big positive value on the 'do' features."""
    mod = types.ModuleType("shap")

    class TreeExplainer:
        def __init__(self, model): self.model = model
        def shap_values(self, X):
            n, f = X.shape
            arr = np.zeros((n, f, 3))
            for name in explain.GROUPS["do"]:
                arr[:, list(X.columns).index(name), :] = 1.0   # every class gets +1 per do-feature
            return arr if new_format else [arr[:, :, k] for k in range(3)]
    mod.TreeExplainer = TreeExplainer
    return mod


def test_shap_path_handles_old_and_new_output_formats():
    X = _frame[_feats].head(5)
    for new_format in (True, False):
        sys.modules["shap"] = _fake_shap(new_format)
        explain._EXPL.clear()
        try:
            scores, cols = explain.shap_scores(_model, X)
        finally:
            del sys.modules["shap"]
        assert scores.shape == (5, len(PARAMS))
        do_idx = PARAMS.index("do")
        assert np.allclose(scores[:, do_idx], len(explain.GROUPS["do"]))
        assert np.allclose(np.delete(scores, do_idx, axis=1), 0)


def test_attribute_falls_back_to_occlusion_when_shap_missing():
    X = _frame[_feats].head(5)
    sys.modules.pop("shap", None)
    _, _, used = explain.attribute(_model, X, _frame["species"].head(5).values, "auto")
    assert used == "occlusion"
