import sys
import json
import pandas as pd
import joblib
from step5_trend import hours_until_danger

now = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-09-08 12:00")

df = pd.read_csv("outputs/step4_risk.csv", parse_dates=["timestamp"])
model, FEATURES = joblib.load("models/risk_model.joblib")

history = df[df["timestamp"] <= now]
latest = history.sort_values("timestamp").groupby("machine_id").tail(1).copy()

latest["status"] = "GREEN"
latest.loc[(latest["risk"] >= 0.3) | latest["anomaly_flag"], "status"] = "AMBER"
latest.loc[latest["risk"] >= 0.7, "status"] = "RED"

reasons = pd.DataFrame(model.booster_.predict(latest[FEATURES], pred_contrib=True)[:, :-1],
                       columns=FEATURES, index=latest.index)

cards = []
for i, row in latest[latest["status"] != "GREEN"].sort_values("risk", ascending=False).iterrows():
    machine = history[history["machine_id"] == row["machine_id"]]
    normal = machine[machine["timestamp"] < "2026-07-22"]["vibration_mm_s"]
    danger = normal.median() + 3 * normal.std()
    last_14_days = machine[machine["timestamp"] > now - pd.Timedelta(days=14)]["vibration_mm_s"]

    cards.append({
        "machine_id": row["machine_id"],
        "machine_type": row["machine_type"],
        "plant": row["plant"],
        "criticality": row["business_criticality"],
        "status": row["status"],
        "risk_72h": round(row["risk"], 2),
        "anomaly": bool(row["anomaly_flag"]),
        "hours_until_danger": hours_until_danger(last_14_days, danger),
        "top_reasons": list(reasons.loc[i].nlargest(3).index),
        "trust_score": round(row["trust_score"], 2),
    })

print("Check at", now)
print(latest["status"].value_counts().to_string())
for c in cards:
    print(c["status"], c["machine_id"], c["machine_type"], "risk", c["risk_72h"], "danger in", c["hours_until_danger"], "h")

json.dump(cards, open("outputs/alert_cards.json", "w"), indent=2)
