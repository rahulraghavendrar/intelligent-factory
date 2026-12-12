import pandas as pd
sensor_df = pd.read_csv("data/processed/clean_sensor_data.csv", parse_dates=["timestamp"])
maintenance_df = pd.read_csv("data/processed/clean_maintenance_data.csv", parse_dates=["event_timestamp"])
sensor_columns = ["temperature_c", "vibration_mm_s"]
for col in sensor_columns:
    machine_medians = sensor_df.groupby("machine_id")[col].transform("median")
    sensor_df[col] = sensor_df[col].fillna(machine_medians)
    sensor_df[col] = sensor_df[col].fillna(sensor_df[col].median())
maintenance_df["technician_id"] = maintenance_df["technician_id"].fillna("Unknown")
print("Sensor missing values:")
print(sensor_df.isnull().sum())
print("Maintenance missing values:")
print(maintenance_df.isnull().sum())
sensor_df.to_csv("data/processed/clean_sensor_data.csv", index=False)
maintenance_df.to_csv("data/processed/clean_maintenance_data.csv", index=False)
print("Missing values handled successfully!")
