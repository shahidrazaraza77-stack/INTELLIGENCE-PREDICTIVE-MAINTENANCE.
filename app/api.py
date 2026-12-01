
# -----------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# -----------------------------------------

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from src.predict import predict_machine
from src.recommendations import generate_recommendations
from src.anomaly_detection import detect_anomaly


# -----------------------------------------
# 2. CREATE FASTAPI APPLICATION
# -----------------------------------------

app = FastAPI(
    title="Intelligent Predictive Maintenance API",
    description="ML-powered machine failure prediction and anomaly detection API",
    version="1.1.0"
)


# -----------------------------------------
# 3. DEFINE SENSOR INPUT SCHEMA
# -----------------------------------------

class MachineSensorInput(BaseModel):

    Type: Literal["L", "M", "H"]

    air_temperature: float = Field(
        ge=250,
        le=350
    )

    process_temperature: float = Field(
        ge=250,
        le=400
    )

    rotational_speed: int = Field(
        ge=0,
        le=5000
    )

    torque: float = Field(
        ge=0,
        le=200
    )

    tool_wear: int = Field(
        ge=0,
        le=300
    )


# -----------------------------------------
# 4. HELPER FUNCTION
# CONVERT API INPUT INTO MODEL FORMAT
# -----------------------------------------

def convert_sensor_input(input_data: MachineSensorInput):

    sensor_data = {
        "Type": input_data.Type,
        "Air temperature [K]": input_data.air_temperature,
        "Process temperature [K]": input_data.process_temperature,
        "Rotational speed [rpm]": input_data.rotational_speed,
        "Torque [Nm]": input_data.torque,
        "Tool wear [min]": input_data.tool_wear
    }

    return sensor_data


# -----------------------------------------
# 5. HOME ENDPOINT
# -----------------------------------------

@app.get("/")
def home():

    return {
        "message": "Intelligent Predictive Maintenance API",
        "status": "Running"
    }


# -----------------------------------------
# 6. HEALTH CHECK ENDPOINT
# -----------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "models": [
            "XGBoost",
            "Isolation Forest"
        ],
        "message": "API is working correctly"
    }


# -----------------------------------------
# 7. MACHINE FAILURE PREDICTION
# XGBOOST MODEL
# -----------------------------------------

@app.post("/predict")
def predict(input_data: MachineSensorInput):

    # Convert API input
    sensor_data = convert_sensor_input(input_data)

    # Call trained XGBoost model
    result = predict_machine(sensor_data)

    # Convert probability into percentage
    probability = result["failure_probability"] * 100

    # Determine machine risk level
    if probability < 20:
        risk_level = "Low"

    elif probability < 40:
        risk_level = "Medium"

    elif probability < 70:
        risk_level = "High"

    else:
        risk_level = "Critical"

    # Generate maintenance recommendations
    recommendations = generate_recommendations(sensor_data)

    # Return prediction results
    return {
        "failure_probability": round(probability, 2),
        "predicted_class": result["predicted_class"],
        "machine_status": result["prediction"],
        "risk_level": risk_level,
        "maintenance_recommendations": recommendations
    }


# -----------------------------------------
# 8. ANOMALY DETECTION
# ISOLATION FOREST MODEL
# -----------------------------------------

@app.post("/anomaly-detect")
def anomaly_detect(input_data: MachineSensorInput):

    # Convert API input
    sensor_data = convert_sensor_input(input_data)

    # Call trained Isolation Forest model
    result = detect_anomaly(sensor_data)

    # Return anomaly detection results
    return result
