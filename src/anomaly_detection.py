
import joblib
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

# --------------------------------------------------
# 2. Load saved Isolation Forest model
# --------------------------------------------------

isolation_model = joblib.load(
    MODEL_DIR / "isolation_forest.joblib"
)

# --------------------------------------------------
# 3. Load saved preprocessing pipeline
# --------------------------------------------------

anomaly_preprocessor = joblib.load(
    MODEL_DIR / "anomaly_preprocessor.joblib"
)

# --------------------------------------------------
# 4. Define expected sensor features
# --------------------------------------------------

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# --------------------------------------------------
# 5. Create anomaly detection function
# --------------------------------------------------

def detect_anomaly(sensor_data):

    # Convert input dictionary into DataFrame
    input_df = pd.DataFrame(
        [sensor_data],
        columns=FEATURE_COLUMNS
    )

    # Preprocess sensor readings
    processed_data = anomaly_preprocessor.transform(
        input_df
    )

    # Predict machine behaviour
    prediction = isolation_model.predict(
        processed_data
    )[0]

    # Calculate anomaly score
    anomaly_score = isolation_model.decision_function(
        processed_data
    )[0]

    # Interpret prediction
    is_anomaly = prediction == -1

    return {
        "anomaly_detected": bool(is_anomaly),
        "machine_behavior": (
            "Anomalous" if is_anomaly else "Normal"
        ),
        "anomaly_score": float(anomaly_score)
    }
