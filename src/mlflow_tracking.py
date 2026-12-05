
import mlflow
import mlflow.xgboost

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. CONFIGURE MLFLOW
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MLFLOW_DB = PROJECT_ROOT / "notebooks" / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)


# --------------------------------------------------
# 2. TRACK XGBOOST EXPERIMENT
# --------------------------------------------------

def log_xgboost_experiment(
    xgb_model,
    X_test_processed,
    y_test,
    threshold=0.40
):

    mlflow.set_experiment("Predictive_Maintenance")

    with mlflow.start_run(
        run_name="XGBoost_Experiment"
    ):

        params = {
            "model_name": "XGBoost",
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "threshold": threshold
        }

        mlflow.log_params(params)

        y_pred = (
            xgb_model.predict_proba(X_test_processed)[:, 1]
            >= threshold
        ).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, y_pred, zero_division=0
            )
        }

        mlflow.log_metrics(metrics)

        mlflow.xgboost.log_model(
            xgb_model=xgb_model,
            name="xgboost_model",
            registered_model_name="PredictiveMaintenance_XGBoost"
        )

        print("\nXGBoost experiment tracked successfully!")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        return metrics
