
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

# Load the dataset
df = pd.read_csv(DATA_DIR / "electricity_demand.csv")

print("Original records:", len(df))

# Convert timestamp
df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

# Sort and remove duplicate timestamps
df = df.sort_values("timestamp")
df = df.drop_duplicates(subset=["timestamp"])

# Ensure regular hourly intervals
df = df.set_index("timestamp").asfreq("h")

# Handle missing values using previous readings
df["demand_mw"] = df["demand_mw"].ffill()
df = df.dropna(subset=["demand_mw"])

df = df.reset_index()

# Convert UTC to German local time
local_time = df["timestamp"].dt.tz_convert(
    "Europe/Berlin"
)

# Feature engineering
df["hour"] = local_time.dt.hour
df["day"] = local_time.dt.day
df["month"] = local_time.dt.month
df["year"] = local_time.dt.year
df["day_of_week"] = local_time.dt.dayofweek

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Save cleaned dataset
output_path = DATA_DIR / "cleaned_electricity.csv"

df.to_csv(output_path, index=False)

print("\nData cleaning completed!")
print("Cleaned records:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nElectricity demand statistics:")
print(df["demand_mw"].describe())

print("\nFirst five records:")
print(df.head())

print("\nSaved to:", output_path)
