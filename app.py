
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from src.live_monitor import show_live_monitor

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="GridSense AI",
    page_icon="⚡",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
[data-testid="stMetric"] {
    background-color: rgba(100, 116, 139, 0.12);
    padding: 20px;
    border-radius: 12px;
    border: 1px solid rgba(100,116,139,0.25);
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# Load datasets
@st.cache_data
def load_data():
    demand = pd.read_csv(
        BASE_DIR / "data" / "cleaned_electricity.csv"
    )

    predictions = pd.read_csv(
        BASE_DIR / "data" / "predictions.csv"
    )

    anomalies = pd.read_csv(
        BASE_DIR / "data" / "anomaly_results.csv"
    )

    for frame in [demand, predictions, anomalies]:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True
        )

    return demand, predictions, anomalies


@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models" / "demand_forecast.pkl"
    )

    features = joblib.load(
        BASE_DIR / "models" / "features.pkl"
    )

    return model, features


from setup_project import setup_project

try:
    with st.spinner("Preparing GridSense AI..."):
        setup_project()
except Exception as e:
    st.error(f"Project setup failed: {e}")
    st.stop()

df, predictions, anomalies = load_data()

# Sidebar
st.sidebar.title("⚡ GridSense AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Monitoring",
        "Demand Analytics",
        "Demand Forecasting",
        "Anomaly Detection",
        "Model Performance",
        "About Project"
    ]
)
st.sidebar.divider()
st.sidebar.write("**Developer:** SIDESH KVS")
st.sidebar.write("**Data source:** OPSD")
st.sidebar.write("**Region:** Germany")
st.sidebar.caption("Historical data analysis")


# PAGE 1: Overview
if page == "Overview":

    st.title("⚡ GridSense AI")
    st.caption(
        "Electricity Demand Forecasting "
        "and Anomaly Detection Platform"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Average Demand",
        f"{df['demand_mw'].mean():,.0f} MW"
    )

    c3.metric(
        "Peak Demand",
        f"{df['demand_mw'].max():,.0f} MW"
    )

    c4.metric(
        "Test Anomalies",
        int((anomalies["anomaly"] == -1).sum())
    )

    st.subheader("Historical Electricity Demand")

    daily = df.set_index("timestamp")[
        "demand_mw"
    ].resample("D").mean().reset_index()

    fig = px.line(
        daily,
        x="timestamp",
        y="demand_mw",
        labels={
            "timestamp": "Date (UTC)",
            "demand_mw": "Demand (MW)"
        }
    )

    fig.update_traces(line_color="#38bdf8")

    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        hourly = df.groupby("hour")[
            "demand_mw"
        ].mean().reset_index()

        fig = px.bar(
            hourly,
            x="hour",
            y="demand_mw",
            title="Average Hourly Demand"
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        counts = anomalies["status"].value_counts()

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.65,
            title="Anomaly Distribution",
            color=counts.index,
            color_discrete_map={
                "Normal": "#22c55e",
                "Anomaly": "#ef4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)


# Live Monitoring Page
elif page == "Live Monitoring":
    show_live_monitor(df)


# PAGE 2: Demand Analytics
elif page == "Demand Analytics":

    st.title("📊 Electricity Demand Analytics")
    start = df["timestamp"].min().date()
    end = df["timestamp"].max().date()

    dates = st.date_input(
        "Select date range (UTC)",
        value=(start, end),
        min_value=start,
        max_value=end
    )

    if len(dates) != 2:
        st.info("Select both start and end dates.")
        st.stop()

    filtered = df[
        (df["timestamp"].dt.date >= dates[0]) &
        (df["timestamp"].dt.date <= dates[1])
    ]

    if filtered.empty:
        st.warning("No data in selected range.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Demand",
        f"{filtered['demand_mw'].mean():,.0f} MW"
    )

    c2.metric(
        "Maximum Demand",
        f"{filtered['demand_mw'].max():,.0f} MW"
    )

    c3.metric(
        "Minimum Demand",
        f"{filtered['demand_mw'].min():,.0f} MW"
    )

    fig = px.line(
        filtered,
        x="timestamp",
        y="demand_mw",
        title="Electricity Demand Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

    monthly = filtered.groupby("month")[
        "demand_mw"
    ].mean().reset_index()

    fig = px.bar(
        monthly,
        x="month",
        y="demand_mw",
        title="Average Monthly Demand"
    )

    st.plotly_chart(fig, use_container_width=True)

    heatmap = filtered.pivot_table(
        values="demand_mw",
        index="day_of_week",
        columns="hour",
        aggfunc="mean"
    )

    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale="Turbo",
        title="Electricity Demand Heatmap",
        labels={
            "x": "Local Hour",
            "y": "Day (Monday = 0)",
            "color": "Demand (MW)"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download Analytics CSV",
        filtered.to_csv(index=False),
        "electricity_analytics.csv",
        "text/csv"
    )


# PAGE 3: Forecasting
elif page == "Demand Forecasting":

    st.title("🔮 Electricity Demand Forecasting")

    st.caption("Powered by XGBoost regression")

    hours = st.slider(
        "Historical test hours to display",
        24, 720, 168, 24
    )

    recent = predictions.tail(hours)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent["timestamp"],
        y=recent["actual_demand"],
        name="Actual Demand",
        line=dict(color="#38bdf8")
    ))

    fig.add_trace(go.Scatter(
        x=recent["timestamp"],
        y=recent["predicted_demand"],
        name="Predicted Demand",
        line=dict(
            color="#f59e0b",
            dash="dash"
        )
    ))

    fig.update_layout(
        title="Actual vs Predicted Demand",
        yaxis_title="Demand (MW)",
        xaxis_title="Timestamp (UTC)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Generate Next-Hour Forecast")

    if st.button("Predict Next Hour"):

        model, features = load_model()

        history = df.sort_values("timestamp")

        next_time = (
            history["timestamp"].iloc[-1]
            + pd.Timedelta(hours=1)
        )

        local = next_time.tz_convert("Europe/Berlin")

        values = history["demand_mw"]

        inputs = pd.DataFrame([{
            "hour": local.hour,
            "day": local.day,
            "month": local.month,
            "day_of_week": local.dayofweek,
            "is_weekend": int(local.dayofweek >= 5),
            "lag_1": values.iloc[-1],
            "lag_24": values.iloc[-24],
            "lag_168": values.iloc[-168],
            "rolling_mean_24": values.tail(24).mean(),
            "rolling_mean_168": values.tail(168).mean()
        }])

        forecast = model.predict(inputs[features])[0]

        st.metric(
            "Predicted Electricity Demand",
            f"{forecast:,.2f} MW"
        )

        st.write("Forecast timestamp:", str(next_time))

        st.info(
            "This forecast is for the hour after "
            "the final historical dataset reading, "
            "not the current real-world hour."
        )


# PAGE 4: Anomaly Detection
elif page == "Anomaly Detection":

    st.title("🚨 Anomaly Detection")

    detected = anomalies[
        anomalies["anomaly"] == -1
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Test Records", len(anomalies))
    c2.metric("Anomalies Detected", len(detected))

    c3.metric(
        "Anomaly Rate",
        f"{len(detected)/len(anomalies)*100:.2f}%"
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=anomalies["timestamp"],
        y=anomalies["demand_mw"],
        name="Electricity Demand",
        line=dict(color="#38bdf8", width=1)
    ))

    fig.add_trace(go.Scatter(
        x=detected["timestamp"],
        y=detected["demand_mw"],
        mode="markers",
        name="Anomalies",
        marker=dict(color="#ef4444", size=7)
    ))

    fig.update_layout(
        title="Detected Electricity Demand Anomalies",
        yaxis_title="Demand (MW)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        f"{len(detected)} unusual readings "
        "identified in historical test data."
    )

    st.subheader("Anomaly Report")

    st.dataframe(
        detected[[
            "timestamp",
            "demand_mw",
            "anomaly_score",
            "status"
        ]],
        use_container_width=True
    )

    st.download_button(
        "Download Anomaly Report",
        detected.to_csv(index=False),
        "anomaly_report.csv",
        "text/csv"
    )


# PAGE 5: Model Performance
elif page == "Model Performance":

    st.title("🎯 Machine Learning Performance")

    actual = predictions["actual_demand"]
    predicted = predictions["predicted_demand"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    c1, c2, c3 = st.columns(3)

    c1.metric("MAE", f"{mae:,.2f} MW")
    c2.metric("RMSE", f"{rmse:,.2f} MW")
    c3.metric("R² Score", f"{r2:.4f}")

    residuals = predictions.copy()

    residuals["error"] = actual - predicted

    fig = px.histogram(
        residuals,
        x="error",
        nbins=60,
        title="Prediction Error Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    model, features = load_model()

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance")

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="XGBoost Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)


# PAGE 6: About
elif page == "About Project":

    st.title("About GridSense AI")

    st.markdown("""
    ### Project Objective

    Analyse historical electricity demand,
    forecast next-hour consumption and detect
    unusual electricity demand patterns.

    ### Technologies

    - Python
    - Pandas and NumPy
    - XGBoost
    - Isolation Forest
    - Streamlit
    - Plotly
    - Scikit-learn

    ### Developer

    **SIDESH KVS**

    Computer Science and Engineering

    Bannari Amman Institute of Technology

    ### Data Source

    Open Power System Data (OPSD)

    ### Current Status

    Historical analytics and machine learning
    forecasting. Live data streaming is not
    connected yet.
    """)

    st.link_button(
        "GitHub Profile",
        "https://github.com/sideshkvs"
    )

st.divider()

st.caption(
    "GridSense AI | Electricity Intelligence Platform "
    "| Developed by SIDESH KVS"
)
