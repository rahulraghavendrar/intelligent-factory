import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

INPUTS = ["vibration_mm_s_1d", "temperature_c_1d", "motor_current_a_1d", "rpm_1d", "load_fraction"]

df = pd.read_csv("outputs/step2_features.csv", parse_dates=["timestamp"])
X = df[INPUTS].fillna(0)

healthy = (df["timestamp"] < "2026-08-25") & ~(df["hours_to_failure"] <= 168)

model = IsolationForest(n_estimators=200, random_state=42)
model.fit(X[healthy])

df["anomaly_score"] = -model.score_samples(X)
threshold = df.loc[healthy, "anomaly_score"].quantile(0.99)
df["anomaly_flag"] = df["anomaly_score"] > threshold

print("Anomaly before failures:", round(df.loc[df["fail_72h"] == 1, "anomaly_flag"].mean() * 100), "%")
print("Anomaly at other times:", round(df.loc[df["fail_72h"] == 0, "anomaly_flag"].mean() * 100, 1), "%")

joblib.dump(model, "models/anomaly_model.joblib")
df.to_csv("outputs/step3_anomaly.csv", index=False)
