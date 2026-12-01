
# --------------------------------------------------
# 1. IMPORT REQUIRED FUNCTIONS
# --------------------------------------------------

from src.predict import predict_machine
from src.anomaly_detection import detect_anomaly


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
