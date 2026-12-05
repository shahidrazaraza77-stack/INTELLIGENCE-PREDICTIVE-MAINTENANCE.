# Intelligent Predictive Maintenance System Architecture

```mermaid
flowchart TD
    A["Industrial Sensor Data<br/>AI4I 2020 Dataset"] --> B["Data Preprocessing"]
    B --> C["Feature Transformation"]
    C --> D["XGBoost Model"]
    C --> E["Isolation Forest"]
    D --> F["Failure Prediction"]
    E --> G["Anomaly Detection"]
    F --> H["Risk Assessment"]
    G --> H
    H --> I["SHAP Explainability"]
    I --> J["Maintenance Recommendations"]
    J --> K["FastAPI Backend"]
    K --> L["Streamlit Dashboard"]
    M["MLflow Tracking & Model Registry"] -.-> D
    M -.-> E
```