
# --------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# --------------------------------------------------

import os
import streamlit as st
import requests
import sys

from pathlib import Path
import matplotlib.pyplot as plt
import shap
import pandas as pd


# --------------------------------------------------
# 2. PROJECT PATH AND IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from src.explainability import (
    explain_prediction,
    get_global_feature_importance
)


# --------------------------------------------------
# 3. API CONFIGURATION
# --------------------------------------------------

# Local Docker Compose default:
# http://api:8000
#
# Cloud deployment:
# Set API_BASE_URL to your public Render API URL.

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://api:8000"
).rstrip("/")

API_URL = f"{API_BASE_URL}/predict"

ANOMALY_API_URL = f"{API_BASE_URL}/anomaly-detect"


# --------------------------------------------------
# 4. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# 5. PROFESSIONAL DASHBOARD STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #F0F2F6;
    font-weight: 700;
}

h2, h3 {
    color: #E6EAF1;
}

div[data-testid="stMetric"] {
    background-color: #1C2333;
    border: 1px solid #30394B;
    padding: 20px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #AAB4C5;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

.stButton > button {
    background-color: #167D9A;
    color: white;
    border: none;
    width: 100%;
    border-radius: 8px;
    height: 3rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #12647A;
    color: white;
}

hr {
    border-color: #30394B;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 6. DASHBOARD HEADING
# --------------------------------------------------

st.title("⚙️ Intelligent Predictive Maintenance System")

st.caption(
    "INDUSTRIAL MACHINE MONITORING | "
    "ML-POWERED HEALTH ANALYTICS"
)

st.write(
    "Monitor machine health and detect unusual machine "
    "behaviour using Machine Learning and Explainable AI."
)

st.divider()


# --------------------------------------------------
# 7. MACHINE SENSOR INPUTS
# --------------------------------------------------

st.subheader("Machine Sensor Information")

col1, col2 = st.columns(2)

with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temperature = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.5
    )

    process_temperature = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=309.8
    )


with col2:

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=0,
        max_value=5000,
        value=1345
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=200.0,
        value=62.7
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=300,
        value=153
    )


st.divider()


# --------------------------------------------------
# 8. MACHINE HEALTH PREDICTION
# --------------------------------------------------

if st.button("Predict Machine Health", type="primary"):

    # Prepare sensor data for SHAP
    sensor_data = {
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }

    # API input format
    api_input = {
        "Type": machine_type,
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear
    }


    # --------------------------------------------------
    # 9. XGBOOST FAILURE PREDICTION API
    # --------------------------------------------------

    st.info("Running machine failure prediction...")

    try:

        response = requests.post(
            API_URL,
            json=api_input,
            timeout=120
        )

        response.raise_for_status()

        api_result = response.json()

    except requests.exceptions.RequestException as e:

        st.error(f"Could not connect to prediction API: {e}")
        st.stop()

    except ValueError:

        st.error("Prediction API returned invalid JSON.")
        st.stop()


    # --------------------------------------------------
    # 10. ISOLATION FOREST ANOMALY DETECTION API
    # --------------------------------------------------

    st.info("Analyzing machine behaviour...")

    anomaly_result = None

    try:

        anomaly_response = requests.post(
            ANOMALY_API_URL,
            json=api_input,
            timeout=120
        )

        anomaly_response.raise_for_status()

        anomaly_result = anomaly_response.json()

    except requests.exceptions.RequestException as e:

        st.warning(
            f"Anomaly detection API could not be reached: {e}"
        )

    except ValueError:

        st.warning(
            "Anomaly detection API returned invalid JSON."
        )


    # --------------------------------------------------
    # 11. EXTRACT FAILURE PREDICTION RESULTS
    # --------------------------------------------------

    probability = api_result["failure_probability"]

    predicted_class = api_result["predicted_class"]

    machine_status = api_result["machine_status"]

    risk_level = api_result["risk_level"]

    recommendations = api_result["maintenance_recommendations"]


    # --------------------------------------------------
    # 12. DISPLAY FAILURE PREDICTION RESULTS
    # --------------------------------------------------

    st.divider()

    st.subheader("📊 Machine Failure Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Failure Probability",
            f"{probability:.2f}%"
        )

    with col2:

        st.metric(
            "Machine Status",
            machine_status
        )

    with col3:

        st.metric(
            "Risk Level",
            risk_level
        )


    # Failure probability visualization

    st.write("Failure Probability Visualization")

    st.progress(probability / 100)

    st.caption(
        f"The model estimates a {probability:.2f}% "
        "probability of machine failure."
    )


    if predicted_class == 1:

        st.error("Potential machine failure detected!")

    else:

        st.success("Machine is predicted to be healthy.")


    # --------------------------------------------------
    # 13. MACHINE BEHAVIOUR ANALYSIS
    # ISOLATION FOREST
    # --------------------------------------------------

    st.divider()

    st.subheader("🔎 Machine Behaviour Analysis")

    if anomaly_result is not None:

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Machine Behaviour",
                anomaly_result["machine_behavior"]
            )

        with col2:

            st.metric(
                "Anomaly Score",
                f'{anomaly_result["anomaly_score"]:.4f}'
            )


        if anomaly_result["anomaly_detected"]:

            st.warning(
                "Unusual machine behaviour detected. "
                "Further inspection may be required."
            )

        else:

            st.success(
                "No unusual machine behaviour detected."
            )


        st.caption(
            "Anomaly score is a decision-function score, "
            "not a failure probability."
        )

    else:

        st.warning(
            "Machine behaviour analysis is unavailable. "
            "Failure prediction is still available."
        )


    # --------------------------------------------------
    # 14. MAINTENANCE RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("🛠️ Maintenance Recommendations")

    for recommendation in recommendations:

        st.warning(recommendation)


    # --------------------------------------------------
    # 15. LOCAL SHAP EXPLAINABILITY
    # --------------------------------------------------

    st.divider()

    st.subheader("🔍 Explainable AI - SHAP Analysis")

    st.write(
        "Understand which machine sensor readings influenced "
        "the model's prediction."
    )

    try:

        explanation = explain_prediction(sensor_data)


        # Individual SHAP waterfall plot

        st.subheader("Individual Prediction Explanation")

        fig, ax = plt.subplots(figsize=(10, 6))

        shap.plots.waterfall(
            explanation,
            show=False
        )

        st.pyplot(
            fig,
            clear_figure=True
        )

        plt.close(fig)


        st.caption(
            "Red features push the model output toward failure. "
            "Blue features push it away from failure."
        )


        # Feature contribution table

        st.subheader("Feature Contribution Details")

        contribution_df = pd.DataFrame({

            "Feature": explanation.feature_names,

            "SHAP Value": explanation.values

        })


        contribution_df["Impact"] = contribution_df[
            "SHAP Value"
        ].apply(

            lambda value: (

                "Increases failure output"

                if value > 0

                else "Decreases failure output"

                if value < 0

                else "No contribution"

            )

        )


        contribution_df["Absolute Impact"] = (
            contribution_df["SHAP Value"].abs()
        )


        contribution_df = contribution_df.sort_values(

            by="Absolute Impact",

            ascending=False

        )


        st.dataframe(

            contribution_df[
                ["Feature", "SHAP Value", "Impact"]
            ],

            width="stretch",

            hide_index=True

        )


        st.info(

            "SHAP values represent contributions to the model's "
            "raw output (log-odds/margin), not direct percentage "
            "changes in failure probability. Numeric feature values "
            "in the waterfall plot are preprocessed values."

        )


    except Exception as e:

        st.error(
            f"SHAP explanation could not be generated: {e}"
        )


# --------------------------------------------------
# 16. GLOBAL SHAP FEATURE IMPORTANCE
# --------------------------------------------------

@st.cache_data
def load_global_importance():

    return get_global_feature_importance()


st.divider()

st.subheader("🌍 Global Feature Importance")

st.write(
    "Understand which sensor features influence "
    "the model's predictions across multiple machines."
)


try:

    # Load cached global SHAP importance

    importance_df = load_global_importance()


    # Create horizontal bar chart

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance_df["Feature"],
        importance_df["Mean SHAP Importance"]
    )

    ax.set_xlabel("Mean Absolute SHAP Value")

    ax.set_ylabel("Machine Sensor Features")

    ax.set_title("Global SHAP Feature Importance")

    # Highest importance appears at the top

    ax.invert_yaxis()

    plt.tight_layout()


    # Display chart

    st.pyplot(
        fig,
        clear_figure=True
    )

    plt.close(fig)


    # Display importance table

    st.subheader("Global Feature Importance Details")

    st.dataframe(
        importance_df,
        width="stretch",
        hide_index=True
    )


    st.caption(
        "Global importance is calculated using mean absolute SHAP "
        "values from a sample of 500 training records. "
        "Higher values indicate greater average influence on "
        "the model's raw output."
    )


except Exception as e:

    st.error(
        f"Global SHAP analysis failed: {e}"
    )


# --------------------------------------------------
# 17. PROJECT INFORMATION
# --------------------------------------------------

st.divider()

st.caption(
    "Intelligent Predictive Maintenance System | "
    "Machine Learning: XGBoost + Isolation Forest | "
    "Explainability: SHAP"
)

st.caption(
    "Academic ML project using the AI4I 2020 Predictive "
    "Maintenance Dataset. Predictions are model estimates, "
    "not certified industrial safety assessments."
)
