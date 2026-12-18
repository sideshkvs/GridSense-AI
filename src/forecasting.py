
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[1]

# Load cleaned dataset
df = pd.read_csv(
    BASE_DIR / "data" / "cleaned_electricity.csv"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df = df.sort_values("timestamp")

# Historical demand features
df["lag_1"] = df["demand_mw"].shift(1)
df["lag_24"] = df["demand_mw"].shift(24)
df["lag_168"] = df["demand_mw"].shift(168)

# Rolling averages using past readings only
df["rolling_mean_24"] = (
    df["demand_mw"].shift(1).rolling(24).mean()
)

df["rolling_mean_168"] = (
    df["demand_mw"].shift(1).rolling(168).mean()
)

df = df.dropna().reset_index(drop=True)

# Input features
features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "rolling_mean_168"
]

X = df[features]
y = df["demand_mw"]

# Chronological train-test split
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Train XGBoost model
print("\nTraining XGBoost model...")

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

# Baseline: previous hour's demand
baseline_mae = mean_absolute_error(
    y_test, X_test["lag_1"]
)

print("\nMODEL PERFORMANCE")
print("---------------------------")
print(f"MAE: {mae:.2f} MW")
print(f"RMSE: {rmse:.2f} MW")
print(f"R2 Score: {r2:.4f}")
print(f"Baseline MAE: {baseline_mae:.2f} MW")

# Save trained model
model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    model,
    model_dir / "demand_forecast.pkl"
)

joblib.dump(
    features,
    model_dir / "features.pkl"
)

# Save evaluation results
results = pd.DataFrame({
    "timestamp": df["timestamp"].iloc[split:],
    "actual_demand": y_test,
    "predicted_demand": predictions
})

results.to_csv(
    BASE_DIR / "data" / "predictions.csv",
    index=False
)

print("\nModel saved successfully!")
print("Predictions saved successfully!")

# Visualize the last 168 test hours
recent = results.tail(168)

plt.figure(figsize=(14, 6))

plt.plot(
    recent["timestamp"],
    recent["actual_demand"],
    label="Actual Demand",
    color="royalblue"
)

plt.plot(
    recent["timestamp"],
    recent["predicted_demand"],
    label="Predicted Demand",
    color="orange",
    linestyle="--"
)

plt.title("Actual vs Predicted Electricity Demand")
plt.xlabel("Timestamp (UTC)")
plt.ylabel("Demand (MW)")
plt.legend()
plt.grid(alpha=0.3)
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
