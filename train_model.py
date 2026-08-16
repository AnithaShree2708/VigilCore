"""
VigilCore - Anomaly Detection Model Training
-----------------------------------------------
Trains an Isolation Forest on simulated sensor data to learn the
"normal" multivariate operating baseline of a machine, then scores
every point in the dataset for anomaly risk.

Run:
    python train_model.py
Output:
    vigilcore_model.pkl        (trained model)
    ../data/scored_data.csv    (data + risk scores)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES = ["vibration_mm_s", "temperature_c", "current_a", "acoustic_db"]

def main():
    df = pd.read_csv("../data/sensor_data.csv")

    X = df[FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train on the first 70% (assumed mostly-normal operating window)
    train_cutoff = int(len(df) * 0.7)
    X_train = X_scaled[:train_cutoff]

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
    )
    model.fit(X_train)

    # Score the full dataset
    raw_scores = model.decision_function(X_scaled)     # higher = more normal
    risk_score = (1 - (raw_scores - raw_scores.min()) /
                  (raw_scores.max() - raw_scores.min())) * 100  # 0-100, higher = riskier
    is_anomaly = model.predict(X_scaled) == -1

    df["risk_score"] = risk_score.round(2)
    df["is_anomaly"] = is_anomaly

    df.to_csv("../data/scored_data.csv", index=False)

    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, "vigilcore_model.pkl")

    n_flagged = int(is_anomaly.sum())
    print(f"Model trained on {train_cutoff} baseline samples.")
    print(f"Flagged {n_flagged}/{len(df)} points as anomalous.")
    print("Saved: vigilcore_model.pkl, ../data/scored_data.csv")


if __name__ == "__main__":
    main()
