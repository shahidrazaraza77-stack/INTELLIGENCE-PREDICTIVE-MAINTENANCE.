# Intelligent Predictive Maintenance System

An end-to-end Machine Learning application that predicts industrial machine failures, detects abnormal machine behavior, explains model predictions, and provides actionable maintenance recommendations.

## Project Overview

The Intelligent Predictive Maintenance System uses the **AI4I 2020 Predictive Maintenance Dataset** to monitor industrial machine conditions and identify potential failures before they occur.

The system combines supervised machine learning, anomaly detection, Explainable AI (XAI), experiment tracking, REST API development, and interactive visualization into one application.

## Key Features

- **Machine Failure Prediction:** XGBoost classification model to predict potential machine failures.
- **Anomaly Detection:** Isolation Forest to identify unusual machine operating conditions.
- **Risk Assessment:** Machine health and risk-level classification.
- **Explainable AI:** SHAP-based explanations for individual predictions and global feature importance.
- **Maintenance Recommendations:** Sensor-based recommendations to support maintenance decisions.
- **Interactive Dashboard:** Streamlit interface for machine monitoring and prediction.
- **REST API:** FastAPI backend for model inference.
- **Experiment Tracking:** MLflow experiment tracking and model registry.
- **Containerization:** Docker and Docker Compose deployment.
- **Automated Testing:** Pytest-based testing with backend code coverage measurement.

## System Architecture

![Intelligent Predictive Maintenance System Architecture](assets/architecture.png)

```text
Industrial Sensor Data
        |
        v
Data Preprocessing
        |
        v
Feature Transformation
        |
        +----------------------+
        |                      |
        v                      v
   XGBoost Model         Isolation Forest
        |                      |
        v                      v
 Failure Prediction      Anomaly Detection
        |                      |
        +----------+-----------+
                   |
                   v
          Risk Assessment
                   |
                   v
       SHAP Explainability
                   |
                   v
       Maintenance Recommendations
                   |
                   v
             FastAPI
                   |
                   v
          Streamlit Dashboard
```

## Machine Learning Models

| Model | Purpose |
|---|---|
| XGBoost | Machine failure prediction |
| Isolation Forest | Anomaly detection |
| SHAP | Model explainability |

## Model Evaluation

The XGBoost model was evaluated on a held-out test dataset containing 2,000 samples.

| Metric | Result |
|---|---:|
| Accuracy | 99% |
| Failure Precision | 83% |
| Failure Recall | 74% |
| Failure F1-score | 78% |
| Decision Threshold | 0.40 |

**Important:** The dataset is imbalanced. Failure recall is particularly important because missed failures can have operational consequences. Further model improvements should focus on reducing false negatives.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Experiment Tracking | MLflow |
| Model Storage | Joblib |
| Database | SQLite |
| Testing | Pytest, pytest-cov |
| Deployment | Docker, Docker Compose |
| Development | Jupyter Notebook, VS Code |

## Project Structure

```text
intelligent-predictive-maintenance/
|
├── app/
│   ├── api.py
│   ├── streamlit_app.py
│   └── __init__.py
|
├── data/
│   └── raw/
│       └── ai4i2020.csv
|
├── models/
│   ├── xgb_model.json
│   ├── preprocessor.joblib
│   ├── model_config.joblib
│   ├── isolation_forest.joblib
│   ├── anomaly_preprocessor.joblib
│   ├── anomaly_config.joblib
│   └── feature_names.joblib
|
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_evaluation.ipynb
│   ├── 06_explainability.ipynb
│   └── 07_anomaly_detection.ipynb
|
├── reports/
|
├── scripts/
│   └── manual_tests/
|
├── src/
│   ├── anomaly_detection.py
│   ├── explainability.py
│   ├── mlflow_tracking.py
│   ├── predict.py
│   └── recommendations.py
|
├── tests/
│   ├── test_api.py
│   ├── test_explainability.py
│   ├── test_ml_models.py
│   └── test_mlflow_tracking.py
|
├── Dockerfile
├── docker-compose.yml
├── pytest.ini
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd intelligent-predictive-maintenance
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application with Docker

Make sure Docker Desktop is running.

```bash
docker compose up --build
```

### 5. Access the application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

## API Usage

The FastAPI backend provides machine prediction and anomaly detection endpoints.

Example prediction request:

```json
{
  "Type": "L",
  "air_temperature": 300.5,
  "process_temperature": 309.8,
  "rotational_speed": 1345,
  "torque": 62.7,
  "tool_wear": 153
}
```

Use the interactive Swagger documentation at:

http://localhost:8000/docs

## Automated Testing

Run the complete automated test suite:

```bash
pytest tests/ -v
```

Run backend coverage:

```bash
pytest tests/ -v --cov=app.api --cov=src --cov-report=term-missing
```

**Latest validation results:**

- 26 automated tests passed.
- 98% backend code coverage.
- 100% FastAPI coverage.
- 100% prediction, anomaly detection, recommendations, and MLflow tracking coverage.
- 94% explainability module coverage.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

The dataset contains industrial machine operating measurements and machine failure labels.

It includes features such as:

- Machine type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

## Future Improvements

- Improve failure recall and reduce false negatives.
- Add real-time industrial sensor data integration.
- Implement model monitoring and drift detection.
- Add authentication and API security.
- Improve deployment with cloud infrastructure.
- Introduce automated model retraining pipelines.

## Project Status

Core machine learning, explainability, anomaly detection, API development, Docker deployment, reliability validation, and automated backend testing are implemented.

Final documentation and GitHub portfolio preparation are in progress.

## Author

**B.Tech Computer Science and Engineering — Artificial Intelligence and Machine Learning**

## Disclaimer

This project is an educational and portfolio implementation. Predictions and maintenance recommendations should not be treated as a substitute for industrial safety systems or professional engineering inspections.

## 🌐 Live Deployment

The Intelligent Predictive Maintenance System is publicly deployed.

- **Live Streamlit Dashboard:** https://predictive-maintenance-streamlit.onrender.com
- **FastAPI Backend:** https://predictive-maintenance-api-m47n.onrender.com
- **API Documentation (Swagger):** https://predictive-maintenance-api-m47n.onrender.com/docs

Note: The free Render services may take 50 seconds or more to wake up after inactivity.
