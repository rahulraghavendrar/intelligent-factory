import os
import json
import warnings
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

NOW = pd.Timestamp("2026-09-08 12:00")
BASELINE_END = "2026-07-22"
SPLIT_DATE = "2026-08-25"
SENSORS = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm", "motor_current_a", "load_fraction"]
KEY_SENSORS = ["vibration_mm_s", "temperature_c", "motor_current_a", "rpm"]


def clean(df):
    df["missing_flag"] = df[SENSORS].isna().any(axis=1)
    df = df.drop_duplicates(subset=["machine_id", "timestamp"] + SENSORS)
    df["conflict_flag"] = df.duplicated(["machine_id", "timestamp"], keep=False)
    df = df.drop_duplicates(["machine_id", "timestamp"]).sort_values(["machine_id", "timestamp"])
    df["gap_flag"] = df.groupby("machine_id")["timestamp"].diff() > pd.Timedelta(hours=6)
    df["impossible_flag"] = (df[SENSORS] < 0).any(axis=1)
    df["stuck_flag"] = df.groupby("machine_id")["vibration_mm_s"].transform(lambda x: x.rolling(6).std()) == 0
    df["overload_flag"] = df["load_fraction"] > 1.0
    df["trust_score"] = (1 - 0.3 * df["missing_flag"] - 0.2 * df["conflict_flag"]
                         - 0.25 * df["impossible_flag"] - 0.25 * df["stuck_flag"])
    return df


def add_features(df):
    normal = df[df["timestamp"] < BASELINE_END].groupby("machine_id")[KEY_SENSORS].agg(["median", "std"])
    for s in KEY_SENSORS:
        z = (df[s] - df["machine_id"].map(normal[s]["median"])) / df["machine_id"].map(normal[s]["std"])
        df[s + "_1d"] = z.groupby(df["machine_id"]).transform(lambda x: x.rolling(4, min_periods=1).mean())
        df[s + "_3d"] = z.groupby(df["machine_id"]).transform(lambda x: x.rolling(12, min_periods=1).mean())
        df[s + "_slope"] = df[s + "_1d"] - df.groupby("machine_id")[s + "_1d"].shift(4)
    return df


def add_labels(df, events):
    failures = events[events["record_type"] == "Failure"][["machine_id", "event_timestamp"]]
    failures = failures.rename(columns={"event_timestamp": "next_failure"}).sort_values("next_failure")
    df = pd.merge_asof(df.sort_values("timestamp"), failures, left_on="timestamp", right_on="next_failure",
                       by="machine_id", direction="forward")
    df["hours_to_failure"] = (df["next_failure"] - df["timestamp"]).dt.total_seconds() / 3600
    df["fail_72h"] = (df["hours_to_failure"] <= 72).astype(int)

    maintenance = events[["machine_id", "event_timestamp"]].rename(columns={"event_timestamp": "last_maintenance"})
    df = pd.merge_asof(df, maintenance.sort_values("last_maintenance"), left_on="timestamp",
                       right_on="last_maintenance", by="machine_id", direction="backward", allow_exact_matches=False)
    df["days_since_maintenance"] = (df["timestamp"] - df["last_maintenance"]).dt.days
    return df.sort_values(["machine_id", "timestamp"])


def add_anomaly_score(df):
    inputs = ["vibration_mm_s_1d", "temperature_c_1d", "motor_current_a_1d", "rpm_1d", "load_fraction"]
    healthy = (df["timestamp"] < SPLIT_DATE) & ~(df["hours_to_failure"] <= 168)
    model = IsolationForest(n_estimators=200, random_state=42)
    model.fit(df.loc[healthy, inputs].fillna(0))
    df["anomaly_score"] = -model.score_samples(df[inputs].fillna(0))
    df["anomaly_flag"] = df["anomaly_score"] > df.loc[healthy, "anomaly_score"].quantile(0.99)
    return df


def train_risk_model(df):
    features = [c for c in df.columns if c.endswith(("_1d", "_3d", "_slope"))]
    features += ["load_fraction", "age_years", "days_since_maintenance", "anomaly_score"]
    train = df[df["timestamp"] < SPLIT_DATE]
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                               class_weight="balanced", random_state=42, verbose=-1)
    model.fit(train[features], train["fail_72h"])
    df["risk"] = model.predict_proba(df[features])[:, 1]

    test = df[df["timestamp"] >= SPLIT_DATE]
    caught = test[test["fail_72h"] == 1].groupby(["machine_id", "next_failure"])["risk"].max() >= 0.5
    false_alarms = test[~(test["hours_to_failure"] <= 168)]["risk"] >= 0.5
    print("Failures caught:", caught.sum(), "/", len(caught))
    print("False alarms:", false_alarms.sum(), "/", len(false_alarms))
    return df, model, features


def hours_until_danger(machine):
    normal = machine[machine["timestamp"] < BASELINE_END]["vibration_mm_s"]
    danger = normal.median() + 3 * normal.std()
    recent = machine[machine["timestamp"] > NOW - pd.Timedelta(days=14)]["vibration_mm_s"]
    smooth = recent.ffill().rolling(4, min_periods=1).mean()
    forecast = ARIMA(smooth.values, order=(1, 1, 1), trend="t").fit().forecast(12)
    for step, value in enumerate(forecast, start=1):
        if value > danger:
            return step * 6
    return None


def check_fleet(df, model, features):
    history = df[df["timestamp"] <= NOW]
    latest = history.groupby("machine_id").tail(1).sort_values("risk", ascending=False)
    latest["status"] = "GREEN"
    latest.loc[(latest["risk"] >= 0.3) | latest["anomaly_flag"], "status"] = "AMBER"
    latest.loc[latest["risk"] >= 0.7, "status"] = "RED"
    reasons = model.booster_.predict(latest[features], pred_contrib=True)[:, :-1]

    cards = []
    for i, (_, row) in enumerate(latest.iterrows()):
        if row["status"] == "GREEN":
            continue
        top_reasons = pd.Series(reasons[i], index=features).nlargest(3).index.tolist()
        cards.append({
            "machine_id": row["machine_id"],
            "machine_type": row["machine_type"],
            "plant": row["plant"],
            "criticality": row["business_criticality"],
            "time": str(NOW),
            "status": row["status"],
            "risk_72h": round(row["risk"], 2),
            "anomaly": bool(row["anomaly_flag"]),
            "hours_until_danger": hours_until_danger(history[history["machine_id"] == row["machine_id"]]),
            "top_reasons": top_reasons,
            "trust_score": round(row["trust_score"], 2),
        })
    return latest, cards


readings = pd.read_csv("data/01_machine_sensor_history.csv", parse_dates=["timestamp"])
events = pd.read_csv("data/02_maintenance_and_incidents.csv", parse_dates=["event_timestamp"])

df = clean(readings)
print(df[["missing_flag", "conflict_flag", "gap_flag", "impossible_flag", "stuck_flag", "overload_flag"]].sum())
print("Failures with no technician:", events["technician_id"].isna().sum())

df = add_features(df)
df = add_labels(df, events)
df = add_anomaly_score(df)
df, model, features = train_risk_model(df)
latest, cards = check_fleet(df, model, features)

print("\nCheck at", NOW)
print(latest["status"].value_counts().to_string())
for card in cards:
    print(card["status"], card["machine_id"], card["machine_type"],
          "risk", card["risk_72h"], "danger in", card["hours_until_danger"], "h")

os.makedirs("outputs", exist_ok=True)
json.dump(cards, open("outputs/alert_cards.json", "w"), indent=2)
