from src.predict import predict_machine


sensor_data = {
    "Type": "L",
    "Air temperature [K]": 300.5,
    "Process temperature [K]": 309.8,
    "Rotational speed [rpm]": 1345,
    "Torque [Nm]": 62.7,
    "Tool wear [min]": 153
}


result = predict_machine(sensor_data)

print("Prediction Results")
print("-------------------")

print(
    "Failure Probability:",
    round(result["failure_probability"] * 100, 2),
    "%"
)

print("Predicted Class:", result["predicted_class"])
print("Machine Status:", result["prediction"])