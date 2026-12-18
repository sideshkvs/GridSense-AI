
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]


@st.cache_resource
def load_live_models():

    forecast_model = joblib.load(
        BASE_DIR / "models" / "demand_forecast.pkl"
    )

    forecast_features = joblib.load(
        BASE_DIR / "models" / "features.pkl"
    )

    anomaly_model = joblib.load(
        BASE_DIR / "models" / "anomaly_model.pkl"
    )

    anomaly_features = joblib.load(
        BASE_DIR / "models" / "anomaly_features.pkl"
    )

    return (
        forecast_model,
        forecast_features,
        anomaly_model,
        anomaly_features
    )


def show_live_monitor(df):

    st.title("⚡ Real-Time Grid Monitoring")

    st.caption(
        "Historical data replay | Germany | OPSD"
    )

    st.info(
        "One historical hour is replayed every "
        "two seconds while the stream is running."
    )

    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    (
        forecast_model,
        forecast_features,
        anomaly_model,
        anomaly_features
    ) = load_live_models()

    if "stream_running" not in st.session_state:
        st.session_state.stream_running = False

    if "stream_index" not in st.session_state:
        st.session_state.stream_index = int(
            len(df) * 0.85
        )

    if "stream_records" not in st.session_state:
        st.session_state.stream_records = []

    c1, c2, c3 = st.columns(3)

    if c1.button("▶ Start Stream"):
        st.session_state.stream_running = True

    if c2.button("⏸ Pause Stream"):
        st.session_state.stream_running = False

    if c3.button("🔄 Reset Stream"):
        st.session_state.stream_running = False
        st.session_state.stream_index = int(
            len(df) * 0.85
        )
        st.session_state.stream_records = []

    interval = (
        "2s" if st.session_state.stream_running
        else None
    )

    @st.fragment(run_every=interval)
    def monitor():

        i = st.session_state.stream_index

        if st.session_state.stream_running:

            if i >= len(df):

                st.session_state.stream_running = False
                st.rerun()

            current = df.iloc[i]

            history = df.iloc[:i]["demand_mw"]

            timestamp = current["timestamp"]

            local = timestamp.tz_convert(
                "Europe/Berlin"
            )

            actual = float(current["demand_mw"])

            # Forecast using previous readings only
            forecast_input = pd.DataFrame([{
                "hour": local.hour,
                "day": local.day,
                "month": local.month,
                "day_of_week": local.dayofweek,
                "is_weekend": int(
                    local.dayofweek >= 5
                ),
                "lag_1": history.iloc[-1],
                "lag_24": history.iloc[-24],
                "lag_168": history.iloc[-168],
                "rolling_mean_24": (
                    history.tail(24).mean()
                ),
                "rolling_mean_168": (
                    history.tail(168).mean()
                )
            }])

            predicted = float(
                forecast_model.predict(
                    forecast_input[forecast_features]
                )[0]
            )

            # Automatic anomaly detection
            anomaly_input = pd.DataFrame([{
                "demand_mw": actual,
                "demand_change": (
                    actual - history.iloc[-1]
                ),
                "demand_deviation": (
                    actual - history.tail(24).mean()
                )
            }])

            anomaly = int(
                anomaly_model.predict(
                    anomaly_input[anomaly_features]
                )[0]
            )

            record = {
                "timestamp": timestamp,
                "actual": actual,
                "predicted": predicted,
                "error": abs(actual - predicted),
                "status": (
                    "Anomaly" if anomaly == -1
                    else "Normal"
                )
            }

            st.session_state.stream_records.append(
                record
            )

            st.session_state.stream_index += 1

        records = st.session_state.stream_records

        if st.session_state.stream_running:
            st.success("STREAM RUNNING")
        else:
            st.info("STREAM PAUSED")

        if not records:
            st.write("Click Start Stream to begin.")
            return

        latest = records[-1]

        st.caption(
            f"Replay timestamp: {latest['timestamp']}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Actual Demand",
            f"{latest['actual']:,.0f} MW"
        )

        c2.metric(
            "Forecast Demand",
            f"{latest['predicted']:,.0f} MW"
        )

        c3.metric(
            "Prediction Error",
            f"{latest['error']:,.0f} MW"
        )

        c4.metric(
            "Grid Status",
            latest["status"]
        )

        if latest["status"] == "Anomaly":
            st.error(
                "ALERT: Unusual electricity "
                "demand detected!"
            )

        stream = pd.DataFrame(records)

        recent = stream.tail(100)

        flagged = recent[
            recent["status"] == "Anomaly"
        ]

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=recent["timestamp"],
            y=recent["actual"],
            name="Actual Demand",
            mode="lines+markers",
            line=dict(color="#38bdf8")
        ))

        fig.add_trace(go.Scatter(
            x=recent["timestamp"],
            y=recent["predicted"],
            name="Predicted Demand",
            mode="lines+markers",
            line=dict(
                color="#f59e0b",
                dash="dash"
            )
        ))

        fig.add_trace(go.Scatter(
            x=flagged["timestamp"],
            y=flagged["actual"],
            name="Anomaly",
            mode="markers",
            marker=dict(
                color="#ef4444",
                size=12
            )
        ))

        fig.update_layout(
            title="Real-Time Electricity Demand Replay",
            xaxis_title="Historical Timestamp (UTC)",
            yaxis_title="Demand (MW)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Processed Readings",
            len(stream)
        )

        c2.metric(
            "Detected Anomalies",
            int(
                (stream["status"] == "Anomaly").sum()
            )
        )

        c3.metric(
            "Streaming MAE",
            f"{stream['error'].mean():,.2f} MW"
        )

        st.subheader("Real-Time Event Log")

        st.dataframe(
            stream.tail(20).iloc[::-1],
            use_container_width=True
        )

        st.download_button(
            "Download Streaming Report",
            stream.to_csv(index=False),
            "streaming_report.csv",
            "text/csv"
        )

    monitor()
