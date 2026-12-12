import pandas as pd

SENSORS = ["vibration_mm_s", "temperature_c", "motor_current_a", "rpm"]

df = pd.read_csv("outputs/step1_clean.csv", parse_dates=["timestamp"])
events = pd.read_csv("data/02_maintenance_and_incidents.csv", parse_dates=["event_timestamp"])

normal = df[df["timestamp"] < "2026-07-22"].groupby("machine_id")[SENSORS].agg(["median", "std"])

for s in SENSORS:
    df[s + "_z"] = (df[s] - df["machine_id"].map(normal[s]["median"])) / df["machine_id"].map(normal[s]["std"])
    df[s + "_1d"] = df.groupby("machine_id")[s + "_z"].transform(lambda x: x.rolling(4, min_periods=1).mean())
    df[s + "_3d"] = df.groupby("machine_id")[s + "_z"].transform(lambda x: x.rolling(12, min_periods=1).mean())
    df[s + "_slope"] = df[s + "_1d"] - df.groupby("machine_id")[s + "_1d"].shift(4)

failures = events[events["record_type"] == "Failure"][["machine_id", "event_timestamp"]]
failures = failures.rename(columns={"event_timestamp": "next_failure"}).sort_values("next_failure")
df = pd.merge_asof(df.sort_values("timestamp"), failures, left_on="timestamp", right_on="next_failure",
                   by="machine_id", direction="forward")
df["hours_to_failure"] = (df["next_failure"] - df["timestamp"]).dt.total_seconds() / 3600
df["fail_72h"] = (df["hours_to_failure"] <= 72).astype(int)

maintenance = events[["machine_id", "event_timestamp"]].rename(columns={"event_timestamp": "last_maintenance"})
df = pd.merge_asof(df, maintenance.sort_values("last_maintenance"), left_on="timestamp", right_on="last_maintenance",
                   by="machine_id", direction="backward", allow_exact_matches=False)
df["days_since_maintenance"] = (df["timestamp"] - df["last_maintenance"]).dt.days

df = df.sort_values(["machine_id", "timestamp"])
print("Readings before a failure (fail_72h = 1):", df["fail_72h"].sum())
df.to_csv("outputs/step2_features.csv", index=False)
