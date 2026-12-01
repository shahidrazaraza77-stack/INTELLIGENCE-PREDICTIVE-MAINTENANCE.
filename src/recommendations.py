def generate_recommendations(sensor_data):

    recommendations = []

    if sensor_data["Torque [Nm]"] > 50:
        recommendations.append(
            "High torque detected. Inspect mechanical load."
        )

    if sensor_data["Tool wear [min]"] > 180:
        recommendations.append(
            "Tool wear is high. Schedule tool inspection."
        )

    if sensor_data["Rotational speed [rpm]"] > 2500:
        recommendations.append(
            "High rotational speed. Check operating conditions."
        )

    if sensor_data["Air temperature [K]"] > 303:
        recommendations.append(
            "Air temperature is elevated. Inspect cooling conditions."
        )

    if sensor_data["Process temperature [K]"] > 313:
        recommendations.append(
            "Process temperature is elevated. Inspect thermal conditions."
        )

    if not recommendations:
        recommendations.append(
            "No immediate sensor-based maintenance warning. Continue routine monitoring."
        )

    return recommendations