
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Select experiment
mlflow.set_experiment("Predictive_Maintenance")

# Start an MLflow run
with mlflow.start_run(run_name="XGBoost_Experiment"):

    # Model parameters
    params = {
        "model_name": "XGBoost",
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "threshold": 0.40
    }

    # Log parameters
    mlflow.log_params(params)

    # Use your existing evaluation variables
    y_pred = (xgb_model.predict_proba(X_test_processed)[:, 1] >= 0.40).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Log metrics
    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print("XGBoost experiment tracked successfully!")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
