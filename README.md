# ⚡ GridSense AI

Electricity Demand Forecasting and Anomaly
Detection using Machine Learning.

## Project Overview

GridSense AI is an end-to-end machine learning
platform for electricity demand forecasting,
anomaly detection and interactive grid monitoring.

## Key Features

- Electricity demand analytics
- XGBoost demand forecasting
- Isolation Forest anomaly detection
- Real-time historical data replay
- Interactive Streamlit dashboard
- Model performance visualization

## Model Performance

| Metric | Result |
|---|---|
| Historical Records | 50,400 |
| R2 Score | 0.9954 |
| MAE | 502.24 MW |
| RMSE | 668.70 MW |
| Detected Anomalies | 58 |
| Anomaly Rate | 0.58% |

## Tech Stack

Python, Pandas, NumPy, XGBoost,
Scikit-learn, Streamlit, Plotly,
Matplotlib and Joblib.

## Installation

Clone the repository:

    git clone https://github.com/sideshkvs/GridSense-AI.git
    cd GridSense-AI

Install dependencies using Python 3.13:

    pip install -r requirements.txt

Generate datasets and train models:

    python src/data_collection.py
    python src/preprocessing.py
    python src/forecasting.py
    python src/anomaly_detection.py

Close the visualization windows when they appear.

Run the application:

    streamlit run app.py

## Dataset

Open Power System Data (OPSD)
Region: Germany
Period: 2015-2020

https://doi.org/10.25832/time_series/2020-10-06

## Limitations

Live monitoring uses historical data replay,
not a live electricity grid connection.

Forecasting uses previously observed demand
for one-step-ahead predictions.

Detected anomalies are statistical indicators,
not confirmed grid failures.

## Developer

SIDESH KVS

Data Analyst | ML Developer

Bannari Amman Institute of Technology

GitHub: https://github.com/sideshkvs