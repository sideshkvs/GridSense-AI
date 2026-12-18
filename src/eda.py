
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_electricity.csv"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

# Chart 1: Electricity demand over time
plt.figure(figsize=(14, 5))

plt.plot(
    df["timestamp"],
    df["demand_mw"],
    color="royalblue",
    linewidth=0.7
)

plt.title("Electricity Demand Over Time")
plt.xlabel("Date")
plt.ylabel("Demand (MW)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Chart 2: Average hourly demand
hourly = df.groupby("hour")["demand_mw"].mean()

plt.figure(figsize=(12, 5))
plt.plot(
    hourly.index,
    hourly.values,
    marker="o",
    color="orange"
)

plt.title("Average Hourly Electricity Demand")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Demand (MW)")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Chart 3: Average monthly demand
monthly = df.groupby("month")["demand_mw"].mean()

plt.figure(figsize=(12, 5))
plt.bar(
    monthly.index,
    monthly.values,
    color="seagreen"
)

plt.title("Average Monthly Electricity Demand")
plt.xlabel("Month")
plt.ylabel("Average Demand (MW)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.show()

# Chart 4: Weekday vs weekend
weekly = df.groupby("is_weekend")["demand_mw"].mean()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Weekday", "Weekend"],
    [weekly.loc[0], weekly.loc[1]],
    color=["royalblue", "orange"]
)

plt.title("Weekday vs Weekend Electricity Demand")
plt.ylabel("Average Demand (MW)")
plt.tight_layout()
plt.show()

print("Exploratory Data Analysis completed!")
