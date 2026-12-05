
# --------------------------------------------------
# 1. IMPORT REQUIRED FUNCTIONS
# --------------------------------------------------

from src.predict import predict_machine
from src.anomaly_detection import detect_anomaly
from src.recommendations import generate_recommendations

# --------------------------------------------------
# 2. SAMPLE MACHINE SENSOR DATA
# --------------------------------------------------

sensor_data = {
    "Type": "L",
    "Air temperature [K]": 300.5,
    "Process temperature [K]": 309.8,
    "Rotational speed [rpm]": 1345,
    "Torque [Nm]": 62.7,
    "Tool wear [min]": 153
}


# --------------------------------------------------
# 3. TEST XGBOOST FAILURE PREDICTION
# --------------------------------------------------

def test_failure_prediction():

    result = predict_machine(sensor_data)

    # Check returned dictionary keys
    assert "failure_probability" in result
    assert "predicted_class" in result
    assert "prediction" in result

    # Check probability range
    assert 0 <= result["failure_probability"] <= 1

    # Check predicted class
    assert result["predicted_class"] in [0, 1]

    # Check prediction label
    assert result["prediction"] in ["Healthy", "Failure"]


# --------------------------------------------------
# 4. TEST ISOLATION FOREST ANOMALY DETECTION
# --------------------------------------------------

def test_anomaly_detection():

    result = detect_anomaly(sensor_data)

    # Check returned dictionary keys
    assert "anomaly_detected" in result
    assert "machine_behavior" in result
    assert "anomaly_score" in result

    # Check anomaly result type
    assert isinstance(result["anomaly_detected"], bool)

    # Check machine behaviour
    assert result["machine_behavior"] in [
        "Normal",
        "Anomalous"
    ]

    # Check anomaly score is numeric
    assert isinstance(result["anomaly_score"], float)


# --------------------------------------------------
# 5. TEST CONSISTENCY OF ANOMALY OUTPUT
# --------------------------------------------------

def test_anomaly_output_consistency():

    result = detect_anomaly(sensor_data)

    if result["anomaly_detected"]:
        assert result["machine_behavior"] == "Anomalous"

    else:
        assert result["machine_behavior"] == "Normal"



# --------------------------------------------------
# 6. TEST HIGH TORQUE RECOMMENDATION
# --------------------------------------------------

def test_high_torque_recommendation():

    test_data = sensor_data.copy()
    test_data["Torque [Nm]"] = 60

    result = generate_recommendations(test_data)

    assert "High torque detected. Inspect mechanical load." in result


# --------------------------------------------------
# 7. TEST HIGH TOOL WEAR RECOMMENDATION
# --------------------------------------------------

def test_high_tool_wear_recommendation():

    test_data = sensor_data.copy()
    test_data["Tool wear [min]"] = 200

    result = generate_recommendations(test_data)

    assert "Tool wear is high. Schedule tool inspection." in result


# --------------------------------------------------
# 8. TEST HIGH ROTATIONAL SPEED RECOMMENDATION
# --------------------------------------------------

def test_high_rotational_speed_recommendation():

    test_data = sensor_data.copy()
    test_data["Rotational speed [rpm]"] = 2600

    result = generate_recommendations(test_data)

    assert "High rotational speed. Check operating conditions." in result


# --------------------------------------------------
# 9. TEST HIGH AIR TEMPERATURE RECOMMENDATION
# --------------------------------------------------

def test_high_air_temperature_recommendation():

    test_data = sensor_data.copy()
    test_data["Air temperature [K]"] = 310

    result = generate_recommendations(test_data)

    assert "Air temperature is elevated. Inspect cooling conditions." in result


# --------------------------------------------------
# 10. TEST HIGH PROCESS TEMPERATURE RECOMMENDATION
# --------------------------------------------------

def test_high_process_temperature_recommendation():

    test_data = sensor_data.copy()
    test_data["Process temperature [K]"] = 320

    result = generate_recommendations(test_data)

    assert "Process temperature is elevated. Inspect thermal conditions." in result


# --------------------------------------------------
# 11. TEST DEFAULT MAINTENANCE RECOMMENDATION
# --------------------------------------------------

def test_default_maintenance_recommendation():

    test_data = {
        "Type": "L",
        "Air temperature [K]": 290,
        "Process temperature [K]": 300,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 30,
        "Tool wear [min]": 50
    }

    result = generate_recommendations(test_data)

    assert result == [
        "No immediate sensor-based maintenance warning. Continue routine monitoring."
    ]
