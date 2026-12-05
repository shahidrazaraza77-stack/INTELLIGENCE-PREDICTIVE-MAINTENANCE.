
import numpy as np
import pandas as pd

from unittest.mock import patch
from scipy.sparse import csr_matrix

from src.explainability import (
    explain_prediction,
    get_global_feature_importance,
    FEATURE_COLUMNS
)


# --------------------------------------------------
# 1. TEST LOCAL SHAP EXPLANATION
# --------------------------------------------------

@patch("src.explainability.explainer")
def test_explain_prediction(mock_explainer):

    mock_explainer.shap_values.return_value = np.array([
        [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
    ])

    mock_explainer.expected_value = 0.25

    sensor_data = {
        "Type": "L",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 309.8,
        "Rotational speed [rpm]": 1345,
        "Torque [Nm]": 62.7,
        "Tool wear [min]": 153
    }

    with patch(
        "src.explainability.preprocessor.transform",
        return_value=np.array([[1, 2, 3, 4, 5, 6]])
    ), patch(
        "src.explainability.preprocessor.get_feature_names_out",
        return_value=np.array(FEATURE_COLUMNS)
    ):

        explanation = explain_prediction(sensor_data)

    assert explanation is not None
    assert len(explanation.values) == 6
    assert float(explanation.base_values) == 0.25


# --------------------------------------------------
# 2. TEST GLOBAL SHAP FEATURE IMPORTANCE
# --------------------------------------------------

@patch("src.explainability.pd.read_csv")
@patch("src.explainability.explainer")
def test_global_feature_importance(
    mock_explainer,
    mock_read_csv
):

    mock_data = pd.DataFrame({
        "Type": ["L", "M", "H", "L", "M"] * 10,
        "Air temperature [K]": [300] * 50,
        "Process temperature [K]": [310] * 50,
        "Rotational speed [rpm]": [1500] * 50,
        "Torque [Nm]": [40] * 50,
        "Tool wear [min]": [100] * 50,
        "Machine failure": [0, 1] * 25
    })

    mock_read_csv.return_value = mock_data

    mock_explainer.shap_values.return_value = np.ones((40, 6))

    with patch(
        "src.explainability.preprocessor.transform",
        return_value=np.ones((40, 6))
    ), patch(
        "src.explainability.preprocessor.get_feature_names_out",
        return_value=np.array(FEATURE_COLUMNS)
    ):

        result = get_global_feature_importance()

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 6

    assert "Feature" in result.columns
    assert "Mean SHAP Importance" in result.columns

    assert result["Mean SHAP Importance"].notna().all()
    assert result["Mean SHAP Importance"].is_monotonic_decreasing


# --------------------------------------------------
# 3. TEST ALTERNATIVE SHAP LIST OUTPUT AND SPARSE DATA
# --------------------------------------------------

@patch("src.explainability.explainer")
def test_explain_prediction_list_output(mock_explainer):

    mock_explainer.shap_values.return_value = [
        np.zeros((1, 6)),
        np.ones((1, 6))
    ]

    mock_explainer.expected_value = np.array([0.10, 0.25])

    sensor_data = {
        "Type": "L",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 309.8,
        "Rotational speed [rpm]": 1345,
        "Torque [Nm]": 62.7,
        "Tool wear [min]": 153
    }

    sparse_data = csr_matrix([[1, 2, 3, 4, 5, 6]])

    with patch(
        "src.explainability.preprocessor.transform",
        return_value=sparse_data
    ), patch(
        "src.explainability.preprocessor.get_feature_names_out",
        return_value=np.array(FEATURE_COLUMNS)
    ):

        explanation = explain_prediction(sensor_data)

    assert np.allclose(explanation.values, np.ones(6))
    assert float(explanation.base_values) == 0.25


# --------------------------------------------------
# 4. TEST THREE-DIMENSIONAL SHAP OUTPUT
# --------------------------------------------------

@patch("src.explainability.explainer")
def test_explain_prediction_three_dimensional_output(
    mock_explainer
):

    mock_explainer.shap_values.return_value = np.array([
        [
            [0.10, 0.20],
            [0.30, 0.40],
            [0.50, 0.60],
            [0.70, 0.80],
            [0.90, 1.00],
            [1.10, 1.20]
        ]
    ])

    mock_explainer.expected_value = np.array([0.25])

    sensor_data = {
        "Type": "L",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 309.8,
        "Rotational speed [rpm]": 1345,
        "Torque [Nm]": 62.7,
        "Tool wear [min]": 153
    }

    with patch(
        "src.explainability.preprocessor.transform",
        return_value=np.array([[1, 2, 3, 4, 5, 6]])
    ), patch(
        "src.explainability.preprocessor.get_feature_names_out",
        return_value=np.array(FEATURE_COLUMNS)
    ):

        explanation = explain_prediction(sensor_data)

    expected_values = np.array([
        0.20, 0.40, 0.60, 0.80, 1.00, 1.20
    ])

    assert np.allclose(explanation.values, expected_values)
    assert float(explanation.base_values) == 0.25
