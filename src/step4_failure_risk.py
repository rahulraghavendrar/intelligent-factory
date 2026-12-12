import pandas as pd
import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score

df = pd.read_csv("outputs/step3_anomaly.csv", parse_dates=["timestamp"])

FEATURES = [c for c in df.columns if c.endswith(("_1d", "_3d", "_slope"))]
FEATURES += ["load_fraction", "age_years", "days_since_maintenance", "anomaly_score"]

train = df[df["timestamp"] < "2026-08-25"]

model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                           class_weight="balanced", random_state=42, verbose=-1)
model.fit(train[FEATURES], train["fail_72h"])

df["risk"] = model.predict_proba(df[FEATURES])[:, 1]
test = df[df["timestamp"] >= "2026-08-25"]

caught = test[test["fail_72h"] == 1].groupby(["machine_id", "next_failure"])["risk"].max() >= 0.5
healthy = test[~(test["hours_to_failure"] <= 168)]
rule = test[test["fail_72h"] == 1].groupby(["machine_id", "next_failure"])["vibration_mm_s_1d"].max() > 2

print("Failures caught:", caught.sum(), "/", len(caught))
print("False alarms:", (healthy["risk"] >= 0.5).sum(), "/", len(healthy))
print("PR-AUC:", round(average_precision_score(test["fail_72h"], test["risk"]), 3))
print("Simple rule caught:", rule.sum(), "/", len(rule))

joblib.dump((model, FEATURES), "models/risk_model.joblib")
df.to_csv("outputs/step4_risk.csv", index=False)
