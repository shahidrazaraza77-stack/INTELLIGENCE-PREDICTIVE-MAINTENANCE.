
import shap
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.predict import xgb_model, preprocessor


# --------------------------------------------------
# 1. CREATE SHAP EXPLAINER ONLY ONCE
# --------------------------------------------------

explainer = shap.TreeExplainer(xgb_model)


# --------------------------------------------------
# 2. FEATURE COLUMNS USED BY THE ML MODEL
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
# 3. LOCAL EXPLANATION
# Explain one machine's prediction
# --------------------------------------------------

def explain_prediction(sensor_data):

    # Convert sensor readings into DataFrame
    input_df = pd.DataFrame(
        [sensor_data],
        columns=FEATURE_COLUMNS
    )

    # Apply the same preprocessing used by the model
    processed_data = preprocessor.transform(input_df)

    # Convert sparse matrix to dense array if necessary
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    # Calculate SHAP values
    shap_values = explainer.shap_values(processed_data)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    values = shap_values[0]

    # Get baseline value
    base_value = explainer.expected_value

    if isinstance(base_value, (list, np.ndarray)):
        base_value = np.asarray(base_value).flatten()

        if len(base_value) > 1:
            base_value = base_value[1]
        else:
            base_value = base_value[0]

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create SHAP Explanation object
    explanation = shap.Explanation(
        values=values,
        base_values=float(base_value),
        data=processed_data[0],
        feature_names=feature_names
    )

    return explanation


# --------------------------------------------------
# 4. GLOBAL FEATURE IMPORTANCE
# Explain which features influence the model overall
# --------------------------------------------------

def get_global_feature_importance():

    # Locate project root directory
    BASE_DIR = Path(__file__).resolve().parents[1]

    # Load original dataset
    data = pd.read_csv(
        BASE_DIR / "data" / "raw" / "ai4i2020.csv"
    )

    # Separate input features and target
    X = data[FEATURE_COLUMNS]
    y = data["Machine failure"]

    # Recreate the original training split
    X_train, _ = train_test_split(
        X,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Apply saved preprocessing pipeline
    processed_data = preprocessor.transform(X_train)

    # Convert sparse matrix to dense array if necessary
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    # Select 500 representative training records
    sample = processed_data[:500]

    # Calculate SHAP values
    shap_values = explainer.shap_values(sample)

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # Calculate mean absolute SHAP importance
    importance = np.abs(shap_values).mean(axis=0)

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create importance DataFrame
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean SHAP Importance": importance
    })

    # Sort from highest to lowest importance
    importance_df = importance_df.sort_values(
        by="Mean SHAP Importance",
        ascending=False
    ).reset_index(drop=True)

    # Return global feature importance
    return importance_df
