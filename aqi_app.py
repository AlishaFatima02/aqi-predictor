import streamlit as st
import pandas as pd
import joblib
import numpy as np
import requests
import zipfile
import io
import plotly.graph_objects as go

# ------------------- Configuration -------------------
REPO = "AlishaFatima02/aqi-predictor"
EXPECTED_FEATURES = [
    'temperature', 'humidity', 'pressure', 'wind_speed', 'wind_deg',
    'co', 'no', 'no2', 'o3', 'so2', 'nh3', 'hour', 'day', 'month'
]

# ------------------- Streamlit UI Settings -------------------
st.set_page_config(page_title="3-Day AQI Forecast", layout="wide")

# Inject custom CSS for styling
def add_custom_styles():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Montserrat', sans-serif;
            overflow: hidden;
            background-color: #101820;
            color:rgb(203, 207, 211);
            height: 100vh;
        }

        .main .block-container {
            padding: 3rem;
            border-radius: 16px;
            background-color: #16222a;
            box-shadow: 0px 4px 30px rgba(0, 0, 0, 0.8);
        }

        h1, h2, h3, h4, h5 {
            color:rgb(33, 100, 131);
        }

        .stTextInput > div > div > input {
            background-color: #1e293b;
            color: white;
            border-radius: 6px;
        }

        .stDataFrame, .stMetric {
            background-color: transparent;
        }
        </style>
    """, unsafe_allow_html=True)

add_custom_styles()

# ------------------- Title Section -------------------
st.markdown("""
    <h1 style='text-align: center; font-size: 40px;'>Air Quality Index (AQI) Forecast</h1>
    <h3 style='text-align: center; color:rgb(38, 103, 133);'>City: Karachi, Pakistan</h3>
    <p style='text-align: center; font-size: 16px;'>Forecast the AQI levels for the next 3 days using real-time data and ML predictions.</p>
""", unsafe_allow_html=True)

# ------------------- Get GitHub Token -------------------
token = st.text_input("Enter your GitHub Personal Access Token (PAT)", type="password")

# ------------------- Load Model -------------------
@st.cache_resource
def load_model():
    return joblib.load("random_forest_aqi_model.pkl")

model = load_model()

# ------------------- Fetch Feature Stores from Last N Runs -------------------
def fetch_last_feature_dfs(repo, token, num_runs=60):
    headers = {"Authorization": f"token {GITHUB_TOKEN}"}
    response = requests.get(url, headers=headers)
    feature_dfs = []
    count = 0
    page = 1

    while count < num_runs:
        runs_url = f"https://api.github.com/repos/{repo}/actions/runs?per_page=100&page={page}"
        runs = requests.get(runs_url, headers=headers).json()

        if "workflow_runs" not in runs or not runs["workflow_runs"]:
            break  # No more runs

        for run in runs["workflow_runs"]:
            if count >= num_runs:
                break

            run_id = run["id"]
            artifacts_url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/artifacts"
            artifacts = requests.get(artifacts_url, headers=headers).json()

            for artifact in artifacts.get("artifacts", []):
                if artifact["name"].startswith("feature-data") or artifact["name"] == "feature_store":
                    download_url = artifact["archive_download_url"]
                    response = requests.get(download_url, headers=headers)

                    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                        for file in z.namelist():
                            if file.endswith("feature_store.csv"):
                                with z.open(file) as f:
                                    df = pd.read_csv(f)
                                    df.columns = df.columns.str.strip()
                                    df = df[EXPECTED_FEATURES].dropna()
                                    if not df.empty:
                                        feature_dfs.append(df)
                                        count += 1
                                    break
                    break
        page += 1

    return feature_dfs if feature_dfs else None


# ------------------- AQI Category Helper -------------------
def categorize_aqi(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"

# ------------------- Predict & Display -------------------
if token:
    dfs = fetch_last_feature_dfs(REPO, token, num_runs=60)

    if dfs is not None:
        st.success(f"Fetched feature_store data from last {len(dfs)} runs.")
        all_inputs = []

        for df in dfs:
            all_inputs.append(df)

        input_df = pd.concat(all_inputs, ignore_index=True)
        predictions = model.predict(input_df)

        # Use last 3 predictions for next 3 days forecast
        forecast = pd.DataFrame({
            "Date": pd.date_range(start=pd.Timestamp.today() + pd.Timedelta(days=1), periods=3).date,
            "Predicted AQI": predictions[-3:].round(1)
        })
        forecast["Category"] = forecast["Predicted AQI"].apply(categorize_aqi)

        st.markdown("""
            <h3 style='text-align:center; color:rgb(38, 103, 133);'>AQI Forecast for Next 3 Days</h3>
        """, unsafe_allow_html=True)

        st.dataframe(forecast.style.set_properties(**{'text-align': 'center'}))

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=forecast["Date"].astype(str),
            y=forecast["Predicted AQI"],
            marker=dict(color=forecast["Predicted AQI"], colorscale='YlOrRd'),
            name="AQI Forecast"
        ))
        fig.update_layout(
            plot_bgcolor='#16222a',
            paper_bgcolor='#16222a',
            font=dict(color='white'),
            xaxis_title="Date",
            yaxis_title="Predicted AQI",
            margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.markdown("### Environmental Conditions Snapshot")
        latest_row = input_df.iloc[-1]
        cols1 = st.columns(3)
        for i, feature in enumerate(["temperature", "humidity", "pressure"]):
            cols1[i].metric(label=feature.capitalize(), value=f"{latest_row[feature]}")

        cols2 = st.columns(3)
        for i, feature in enumerate(["co", "no2", "o3"]):
            cols2[i].metric(label=feature.upper(), value=f"{latest_row[feature]}")
    else:
        st.error("Could not fetch any feature_store artifacts from GitHub.")
else:
    st.info("Please enter your GitHub token to continue.")

