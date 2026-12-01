@'

\# Intelligent Predictive Maintenance System



An end-to-end Machine Learning application that monitors industrial machine sensor data, predicts potential machine failures, detects abnormal machine behavior, and provides maintenance recommendations.



\## Project Overview



This project uses the AI4I 2020 Predictive Maintenance dataset to build an intelligent machine monitoring system.



It combines Machine Learning, Explainable AI, anomaly detection, experiment tracking, and API development in one application.



\## Key Features



\- Machine failure prediction using XGBoost

\- Anomaly detection using Isolation Forest

\- Machine health and risk assessment

\- SHAP-based model explainability

\- Maintenance recommendations

\- Interactive Streamlit dashboard

\- FastAPI backend for model inference

\- MLflow experiment tracking and model registry

\- Automated testing with Pytest



\## Technology Stack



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

| Testing | Pytest |



\## Project Structure



```text

intelligent-predictive-maintenance/

├── app/

│   ├── api.py

│   └── streamlit\_app.py

├── data/

│   ├── raw/

│   └── processed/

├── models/

├── notebooks/

├── reports/

├── scripts/

│   └── manual\_tests/

├── src/

│   ├── anomaly\_detection.py

│   ├── explainability.py

│   ├── mlflow\_tracking.py

│   ├── predict.py

│   └── recommendations.py

├── tests/

│   ├── test\_api.py

│   └── test\_ml\_models.py

├── pytest.ini

├── requirements.txt

└── README.md

