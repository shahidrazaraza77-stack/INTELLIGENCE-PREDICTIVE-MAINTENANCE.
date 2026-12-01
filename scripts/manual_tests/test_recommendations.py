from src.recommendations import generate_recommendations

sensor_data = {
    "Type": "L",
    "Air temperature [K]": 300.5,
    "Process temperature [K]": 309.8,
    "Rotational speed [rpm]": 1345,
    "Torque [Nm]": 62.7,
    "Tool wear [min]": 153
}

recommendations = generate_recommendations(sensor_data)

print("Maintenance Recommendations")
print("---------------------------")

for recommendation in recommendations:
    print("-", recommendation)