"""
VigilCore - Real-time Inference Helper
------------------------------------------
Loads the trained Isolation Forest model and scores a single new
sensor reading. Used by the FastAPI backend for live predictions.
"""

import joblib
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "vigilcore_model.pkl")

_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def score_reading(vibration: float, temperature: float, current: float, acoustic: float) -> dict:
    """Score a single sensor reading and return risk info + explainability."""
    bundle = _load()
    model = bundle["model"]
    scaler = bundle["scaler"]

    x = np.array([[vibration, temperature, current, acoustic]])
    x_scaled = scaler.transform(x)

    raw_score = model.decision_function(x_scaled)[0]
    is_anomaly = model.predict(x_scaled)[0] == -1

    # Simple explainability: how many std-devs each feature is from the
    # scaler's training mean (larger = more likely driving the anomaly)
    contributions = {}
    for i, feat in enumerate(bundle["features"]):
        contributions[feat] = round(float(abs(x_scaled[0][i])), 2)

    top_driver = max(contributions, key=contributions.get)

    return {
        "risk_score": round(float((1 - raw_score) * 50), 2),  # rough 0-100ish scale
        "is_anomaly": bool(is_anomaly),
        "feature_contributions": contributions,
        "top_driver": top_driver,
    }
