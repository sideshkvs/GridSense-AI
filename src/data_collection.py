
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

URL = (
    "https://data.open-power-system-data.org/"
    "time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)

print("Downloading electricity demand dataset...")
print("Please wait. The source file is around 124 MB.")

df = pd.read_csv(
    URL,
    usecols=[
        "utc_timestamp",
        "DE_load_actual_entsoe_transparency"
    ]
)

df = df.rename(columns={
    "utc_timestamp": "timestamp",
    "DE_load_actual_entsoe_transparency": "demand_mw"
})

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp")

output_path = DATA_DIR / "electricity_demand.csv"

df.to_csv(output_path, index=False)

print("\nDataset downloaded successfully!")
print("Total records:", len(df))
print("Saved to:", output_path)

print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset information:")
df.info()
