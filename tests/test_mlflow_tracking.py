
import numpy as np

from unittest.mock import patch, MagicMock

from src.mlflow_tracking import log_xgboost_experiment


@patch("src.mlflow_tracking.mlflow.xgboost.log_model")
@patch("src.mlflow_tracking.mlflow.log_metrics")
@patch("src.mlflow_tracking.mlflow.log_params")
@patch("src.mlflow_tracking.mlflow.start_run")
@patch("src.mlflow_tracking.mlflow.set_experiment")
def test_log_xgboost_experiment(
    mock_set_experiment,
    mock_start_run,
    mock_log_params,
    mock_log_metrics,
    mock_log_model
):

    # Mock MLflow run context
    mock_start_run.return_value.__enter__ = MagicMock()
    mock_start_run.return_value.__exit__ = MagicMock(
        return_value=False
    )

    # Mock XGBoost model
    mock_model = MagicMock()

    mock_model.predict_proba.return_value = np.array([
        [0.90, 0.10],
        [0.20, 0.80],
        [0.70, 0.30],
        [0.10, 0.90]
    ])

    # Test data
    X_test = np.array([
        [1, 2],
        [3, 4],
        [5, 6],
        [7, 8]
    ])

    y_test = np.array([0, 1, 0, 1])

    # Execute function
    result = log_xgboost_experiment(
        mock_model,
        X_test,
        y_test,
        threshold=0.40
    )

    # Check experiment configuration
    mock_set_experiment.assert_called_once_with(
        "Predictive_Maintenance"
    )

    # Check run configuration
    mock_start_run.assert_called_once_with(
        run_name="XGBoost_Experiment"
    )

    # Check model parameters
    mock_log_params.assert_called_once()

    params = mock_log_params.call_args[0][0]

    assert params["model_name"] == "XGBoost"
    assert params["threshold"] == 0.40

    # Check calculated metrics
    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0

    # Check metric logging
    mock_log_metrics.assert_called_once_with(result)

    # Check model logging without registering a real model
    mock_log_model.assert_called_once()

    model_args = mock_log_model.call_args.kwargs

    assert model_args["xgb_model"] is mock_model
    assert model_args["name"] == "xgboost_model"
    assert (
        model_args["registered_model_name"]
        == "PredictiveMaintenance_XGBoost"
    )
