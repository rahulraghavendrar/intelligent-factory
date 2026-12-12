import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/eda", exist_ok=True)
sensor_path = list(Path("data").glob("*machine_sensor_history.csv"))
maintenance_path = list(Path("data").glob("*maintenance_and_incidents.csv"))
sensor_df = pd.read_csv(sensor_path[0])
maintenance_df = pd.read_csv(maintenance_path[0])
print("\nBoth datasets loaded successfully!")
print("\nSensor Dataset Shape:", sensor_df.shape)
print("Maintenance Dataset Shape:", maintenance_df.shape)
print("\nSensor Dataset Columns:")
print(sensor_df.columns.tolist())
print("\nMaintenance Dataset Columns:")
print(maintenance_df.columns.tolist())
print("\nSensor Dataset:")
print(sensor_df.head())
print("\nMaintenance Dataset:")
print(maintenance_df.head())
sensor_df["timestamp"] = pd.to_datetime(
    sensor_df["timestamp"], errors="coerce"
)
maintenance_df["event_timestamp"] = pd.to_datetime(
    maintenance_df["event_timestamp"], errors="coerce"
)
sensor_df = sensor_df.drop_duplicates().copy()
maintenance_df = maintenance_df.drop_duplicates().copy()
print("Missing values in Sensor Dataset:")
print(sensor_df.isnull().sum())
print("\nMissing values in Maintenance Dataset:")
print(maintenance_df.isnull().sum())
print("\nRemaining sensor duplicates:", sensor_df.duplicated().sum())
print("Remaining maintenance duplicates:", maintenance_df.duplicated().sum())
print("\nUnique machines in Sensor Dataset:",
      sensor_df["machine_id"].nunique())
print("Unique machines in Maintenance Dataset:",
      maintenance_df["machine_id"].nunique())
sensor_df.to_csv(
    "data/processed/clean_sensor_data.csv", index=False
)
maintenance_df.to_csv(
    "data/processed/clean_maintenance_data.csv", index=False
)
print("\nCleaned datasets saved successfully!")
sensor_df = sensor_df.copy()
maintenance_df = maintenance_df.copy()
sensor_columns = ["temperature_c", "vibration_mm_s"]
for col in sensor_columns:
    machine_medians = sensor_df.groupby("machine_id")[col].transform("median")
    sensor_df[col] = sensor_df[col].fillna(machine_medians)
    sensor_df[col] = sensor_df[col].fillna(sensor_df[col].median())
maintenance_df["technician_id"] = (
    maintenance_df["technician_id"].fillna("Unknown")
)
print("Sensor missing values:")
print(sensor_df.isnull().sum())
print("\nMaintenance missing values:")
print(maintenance_df.isnull().sum())
sensor_df.to_csv(
    "data/processed/clean_sensor_data.csv", index=False
)
maintenance_df.to_csv(
    "data/processed/clean_maintenance_data.csv", index=False
)
print("\nMissing values handled successfully!")
failures_df = maintenance_df[
    maintenance_df["record_type"].str.strip().str.lower() == "failure"
].copy()
failures_df = failures_df[
    [
        "machine_id",
        "event_timestamp",
        "component",
        "severity",
        "downtime_hours",
        "recorded_cost_inr"
    ]
].copy()
failures_df = failures_df.rename(columns={
    "event_timestamp": "next_failure_timestamp",
    "component": "failed_component",
    "severity": "failure_severity",
    "downtime_hours": "failure_downtime_hours",
    "recorded_cost_inr": "failure_cost_inr"
})
sensor_sorted = sensor_df.sort_values("timestamp").copy()
failures_sorted = failures_df.sort_values(
    "next_failure_timestamp"
).copy()
integrated_df = pd.merge_asof(
    sensor_sorted,
    failures_sorted,
    left_on="timestamp",
    right_on="next_failure_timestamp",
    by="machine_id",
    direction="forward",
    allow_exact_matches=False
)
integrated_df["hours_to_failure"] = (
    integrated_df["next_failure_timestamp"] -
    integrated_df["timestamp"]
).dt.total_seconds() / 3600
integrated_df["failure_within_24h"] = (
    integrated_df["hours_to_failure"].between(
        0, 24, inclusive="both"
    )
).astype(int)
print("Integrated dataset shape:", integrated_df.shape)
print("\nFailure label distribution:")
print(integrated_df["failure_within_24h"].value_counts())
print("\nSample integrated data:")
print(integrated_df.head(10))
integrated_df.to_csv(
    "data/processed/integrated_sensor_failure_data.csv",
    index=False
)
df = integrated_df.copy()
df["timestamp"] = pd.to_datetime(df["timestamp"])
sensor_columns = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "rpm",
    "motor_current_a",
    "load_fraction"
]
print("SENSOR STATISTICS")
print(df[sensor_columns].describe())
df[sensor_columns].hist(
    figsize=(14, 10),
    bins=30
)
plt.suptitle("Distribution of Machine Sensor Readings")
plt.tight_layout()
plt.savefig("outputs/eda/sensor_distributions.png")
plt.close("all")
plt.figure(figsize=(10, 7))
sns.heatmap(
    df[sensor_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Sensor Parameter Correlation")
plt.savefig("outputs/eda/sensor_correlation.png")
plt.close("all")
machine_analysis = df.groupby("machine_type")[
    sensor_columns
].mean()
print(machine_analysis)
machine_analysis.plot(
    kind="bar",
    figsize=(14, 6),
    subplots=True,
    layout=(3, 2),
    legend=False
)
plt.suptitle("Average Sensor Behaviour by Machine Type")
plt.tight_layout()
plt.savefig("outputs/eda/machine_type_averages.png")
plt.close("all")
failure_comparison = df.groupby(
    "failure_within_24h"
)[sensor_columns].mean()
print("Average Sensor Values by Failure Label")
print(failure_comparison)
failure_comparison.T.plot(
    kind="bar",
    figsize=(12, 6)
)
plt.title("Sensor Behaviour: Failure vs Non-Failure")
plt.ylabel("Average Sensor Value")
plt.xticks(rotation=45)
plt.legend(["No failure within 24h", "Failure within 24h"])
plt.tight_layout()
plt.savefig("outputs/eda/failure_vs_normal.png")
plt.close("all")
print("\nIntegration completed successfully!")
