import pandas as pd
sensor_df = pd.read_csv("data/processed/clean_sensor_data.csv", parse_dates=["timestamp"])
maintenance_df = pd.read_csv("data/processed/clean_maintenance_data.csv", parse_dates=["event_timestamp"])
failures_df = maintenance_df[maintenance_df["record_type"].str.strip().str.lower() == "failure"].copy()
failures_df = failures_df[["machine_id", "event_timestamp", "component", "severity", "downtime_hours", "recorded_cost_inr"]].copy()
failures_df = failures_df.rename(columns={
    "event_timestamp": "next_failure_timestamp",
    "component": "failed_component",
    "severity": "failure_severity",
    "downtime_hours": "failure_downtime_hours",
    "recorded_cost_inr": "failure_cost_inr"
})
sensor_sorted = sensor_df.sort_values("timestamp").copy()
failures_sorted = failures_df.sort_values("next_failure_timestamp").copy()
integrated_df = pd.merge_asof(
    sensor_sorted,
    failures_sorted,
    left_on="timestamp",
    right_on="next_failure_timestamp",
    by="machine_id",
    direction="forward",
    allow_exact_matches=False
)
integrated_df["hours_to_failure"] = (integrated_df["next_failure_timestamp"] - integrated_df["timestamp"]).dt.total_seconds() / 3600
integrated_df["failure_within_24h"] = integrated_df["hours_to_failure"].between(0, 24, inclusive="both").astype(int)
print("Integrated dataset shape:", integrated_df.shape)
print("Failure label distribution:")
print(integrated_df["failure_within_24h"].value_counts())
print("Sample integrated data:")
print(integrated_df.head(10))
integrated_df.to_csv("data/processed/integrated_sensor_failure_data.csv", index=False)
print("Integration completed successfully!")
