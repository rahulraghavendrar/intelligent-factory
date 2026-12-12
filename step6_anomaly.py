import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("data/processed/integrated_sensor_failure_data.csv", parse_dates=["timestamp"])
features = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "rpm",
    "motor_current_a",
    "load_fraction"
]
X = df[features].copy()
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42
)
model.fit(X_scaled)
predictions = model.predict(X_scaled)
df["anomaly"] = np.where(predictions == -1, 1, 0)
df["anomaly_score"] = model.decision_function(X_scaled)
anomalies = df[df["anomaly"] == 1]
print("Total anomalies found:", len(anomalies))
print("Anomalies in the 24 hours before a failure:", anomalies["failure_within_24h"].sum())
print(
    anomalies[
        [
            "machine_id",
            "machine_type",
            "timestamp",
            "temperature_c",
            "vibration_mm_s",
            "pressure_psi",
            "rpm",
            "motor_current_a",
            "load_fraction",
            "anomaly_score"
        ]
    ].head(20)
)
os.makedirs("outputs", exist_ok=True)
df.to_csv("data/processed/anomaly_data.csv", index=False)
anomalies.to_csv("outputs/anomalies.csv", index=False)
print("Anomaly detection completed successfully!")
