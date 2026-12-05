
# --------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# --------------------------------------------------

from fastapi.testclient import TestClient
from app.api import app
from unittest.mock import patch

# --------------------------------------------------
# 2. CREATE TEST CLIENT
# --------------------------------------------------

client = TestClient(app)


# --------------------------------------------------
# 3. SAMPLE SENSOR INPUT
# --------------------------------------------------

sensor_data = {
    "Type": "L",
    "air_temperature": 300.5,
    "process_temperature": 309.8,
    "rotational_speed": 1345,
    "torque": 62.7,
    "tool_wear": 153
}


# --------------------------------------------------
# 4. TEST HOME ENDPOINT
# --------------------------------------------------

def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json()["status"] == "Running"


# --------------------------------------------------
# 5. TEST HEALTH ENDPOINT
# --------------------------------------------------

def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# --------------------------------------------------
# 6. TEST FAILURE PREDICTION API
# --------------------------------------------------

def test_predict_endpoint():

    response = client.post(
        "/predict",
        json=sensor_data
    )

    assert response.status_code == 200

    result = response.json()

    assert "failure_probability" in result
    assert "machine_status" in result
    assert "risk_level" in result
    assert "maintenance_recommendations" in result


# --------------------------------------------------
# 7. TEST ANOMALY DETECTION API
# --------------------------------------------------

def test_anomaly_endpoint():

    response = client.post(
        "/anomaly-detect",
        json=sensor_data
    )

    assert response.status_code == 200

    result = response.json()

    assert "anomaly_detected" in result
    assert "machine_behavior" in result
    assert "anomaly_score" in result


# --------------------------------------------------
# 8. TEST INVALID INPUT
# --------------------------------------------------

def test_invalid_machine_type():

    invalid_data = sensor_data.copy()

    invalid_data["Type"] = "X"

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422

# --------------------------------------------------
# 9. TEST INVALID AIR TEMPERATURE
# --------------------------------------------------

def test_invalid_air_temperature():

    invalid_data = sensor_data.copy()

    invalid_data["air_temperature"] = 500

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422


# --------------------------------------------------
# 10. TEST NEGATIVE TOOL WEAR
# --------------------------------------------------

def test_negative_tool_wear():

    invalid_data = sensor_data.copy()

    invalid_data["tool_wear"] = -10

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422


# --------------------------------------------------
# 11. TEST MISSING SENSOR INPUT
# --------------------------------------------------

def test_missing_sensor_input():

    invalid_data = sensor_data.copy()

    del invalid_data["torque"]

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422

# --------------------------------------------------
# 12. TEST LOW RISK LEVEL
# --------------------------------------------------

@patch("app.api.predict_machine")
def test_low_risk_level(mock_predict):

    mock_predict.return_value = {
        "failure_probability": 0.10,
        "predicted_class": 0,
        "prediction": "Healthy"
    }

    response = client.post("/predict", json=sensor_data)

    assert response.status_code == 200
    assert response.json()["risk_level"] == "Low"


# --------------------------------------------------
# 13. TEST MEDIUM RISK LEVEL
# --------------------------------------------------

@patch("app.api.predict_machine")
def test_medium_risk_level(mock_predict):

    mock_predict.return_value = {
        "failure_probability": 0.30,
        "predicted_class": 0,
        "prediction": "Healthy"
    }

    response = client.post("/predict", json=sensor_data)

    assert response.status_code == 200
    assert response.json()["risk_level"] == "Medium"


# --------------------------------------------------
# 14. TEST HIGH RISK LEVEL
# --------------------------------------------------

@patch("app.api.predict_machine")
def test_high_risk_level(mock_predict):

    mock_predict.return_value = {
        "failure_probability": 0.50,
        "predicted_class": 1,
        "prediction": "Failure"
    }

    response = client.post("/predict", json=sensor_data)

    assert response.status_code == 200
    assert response.json()["risk_level"] == "High"


# --------------------------------------------------
# 15. TEST CRITICAL RISK LEVEL
# --------------------------------------------------

@patch("app.api.predict_machine")
def test_critical_risk_level(mock_predict):

    mock_predict.return_value = {
        "failure_probability": 0.80,
        "predicted_class": 1,
        "prediction": "Failure"
    }

    response = client.post("/predict", json=sensor_data)

    assert response.status_code == 200
    assert response.json()["risk_level"] == "Critical"
