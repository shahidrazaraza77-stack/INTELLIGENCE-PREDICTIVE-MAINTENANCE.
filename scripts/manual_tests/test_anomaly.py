
from src.anomaly_detection import detect_anomaly

sensor_data = {
    "Type": "L",
    "Air temperature [K]": 300.5,
    "Process temperature [K]": 309.8,
    "Rotational speed [rpm]": 1345,
    "Torque [Nm]": 62.7,
    "Tool wear [min]": 153
}

result = detect_anomaly(sensor_data)

print("Anomaly Detection Results:")
print(result)
