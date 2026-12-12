import pandas as pd

SENSORS = ["temperature_c", "vibration_mm_s", "pressure_psi", "rpm", "motor_current_a", "load_fraction"]

df = pd.read_csv("data/01_machine_sensor_history.csv", parse_dates=["timestamp"])
events = pd.read_csv("data/02_maintenance_and_incidents.csv")

df["missing_flag"] = df[SENSORS].isna().any(axis=1)

exact_duplicates = df.drop(columns="reading_id").duplicated()
df = df[~exact_duplicates]

df["conflict_flag"] = df.duplicated(["machine_id", "timestamp"], keep=False)
df = df.drop_duplicates(["machine_id", "timestamp"])

df = df.sort_values(["machine_id", "timestamp"])
hours_gap = df.groupby("machine_id")["timestamp"].diff().dt.total_seconds() / 3600
df["gap_flag"] = hours_gap > 6

df["impossible_flag"] = (df[SENSORS] < 0).any(axis=1)

spread_last_6 = df.groupby("machine_id")["vibration_mm_s"].transform(lambda x: x.rolling(6).std())
df["stuck_flag"] = spread_last_6 == 0

df["overload_flag"] = df["load_fraction"] > 1.0

df["trust_score"] = 1 - 0.3 * df["missing_flag"] - 0.2 * df["conflict_flag"] - 0.25 * df["impossible_flag"] - 0.25 * df["stuck_flag"]

print("Missing values:", df["missing_flag"].sum())
print("Exact duplicates removed:", exact_duplicates.sum())
print("Conflicting readings:", df["conflict_flag"].sum())
print("Gaps:", df["gap_flag"].sum())
print("Impossible values:", df["impossible_flag"].sum())
print("Stuck sensor:", df["stuck_flag"].sum())
print("Overload:", df["overload_flag"].sum())
print("Failures with no technician:", events["technician_id"].isna().sum())

df.to_csv("outputs/step1_clean.csv", index=False)
