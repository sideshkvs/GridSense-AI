
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parents[1]

# Load cleaned electricity dataset
df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_electricity.csv"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp").reset_index(drop=True)

# Feature engineering
df["demand_change"] = df["demand_mw"].diff()

df["rolling_mean"] = (
    df["demand_mw"].shift(1).rolling(24).mean()
)

df["demand_deviation"] = (
    df["demand_mw"] - df["rolling_mean"]
)

df = df.dropna().reset_index(drop=True)

features = [
    "demand_mw",
    "demand_change",
    "demand_deviation"
]

X = df[features]

# Chronological train-test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

print("Training Isolation Forest model...")

# Create anomaly detection model
model = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

# Train using historical data
model.fit(X_train)

# Detect anomalies in unseen test data
results = df.iloc[split:].copy()

results["anomaly"] = model.predict(X_test)

results["anomaly_score"] = (
    model.decision_function(X_test)
)

results["status"] = results["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

anomalies = results[results["anomaly"] == -1]

# Display results
print("\nANOMALY DETECTION RESULTS")
print("-----------------------------")
print("Training records:", len(X_train))
print("Testing records:", len(results))
print("Normal readings:", len(results) - len(anomalies))
print("Anomalies detected:", len(anomalies))

percentage = len(anomalies) / len(results) * 100

print(f"Anomaly percentage: {percentage:.2f}%")

# Save model
joblib.dump(
    model,
    BASE_DIR / "models" / "anomaly_model.pkl"
)

# Save feature names
joblib.dump(
    features,
    BASE_DIR / "models" / "anomaly_features.pkl"
)

# Save results
results.to_csv(
    BASE_DIR / "data" / "anomaly_results.csv",
    index=False
)

print("\nAnomaly model saved successfully!")
print("Anomaly results saved successfully!")

# Visualize test results
plt.figure(figsize=(15, 6))

plt.plot(
    results["timestamp"],
    results["demand_mw"],
    color="royalblue",
    linewidth=0.8,
    label="Electricity Demand"
)

plt.scatter(
    anomalies["timestamp"],
    anomalies["demand_mw"],
    color="red",
    s=20,
    label="Detected Anomaly"
)

plt.title("Electricity Demand Anomaly Detection")
plt.xlabel("Timestamp")
plt.ylabel("Demand (MW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
