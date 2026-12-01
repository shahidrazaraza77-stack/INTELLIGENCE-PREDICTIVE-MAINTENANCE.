
import joblib
import pandas as pd
import xgboost as xgb

from pathlib import Path


# --------------------------------------------------
# 1. LOCATE PROJECT AND MODEL DIRECTORY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# 2. LOAD SAVED XGBOOST MODEL
# --------------------------------------------------

xgb_model = xgb.XGBClassifier()

xgb_model.load_model(
    MODEL_DIR / "xgb_model.json"
)


# --------------------------------------------------
# 3. LOAD PREPROCESSING PIPELINE
# --------------------------------------------------

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.joblib"
)


# --------------------------------------------------
# 4. LOAD MODEL CONFIGURATION
# --------------------------------------------------

model_config = joblib.load(
    MODEL_DIR / "model_config.joblib"
)

THRESHOLD = model_config["threshold"]


# --------------------------------------------------
# 5. DEFINE EXPECTED INPUT FEATURES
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
# 6. MACHINE FAILURE PREDICTION
# --------------------------------------------------

def predict_machine(sensor_data):

    input_df = pd.DataFrame(
        [sensor_data],
        columns=FEATURE_COLUMNS
    )

    # Apply preprocessing
    processed_data = preprocessor.transform(input_df)

    # Predict failure probability
    probability = xgb_model.predict_proba(
        processed_data
    )[0][1]

    # Apply classification threshold
    predicted_class = int(probability >= THRESHOLD)

    return {
        "failure_probability": float(probability),
        "predicted_class": predicted_class,
        "prediction": (
            "Failure" if predicted_class == 1
            else "Healthy"
        )
    }
