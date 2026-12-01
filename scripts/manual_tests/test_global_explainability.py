
from src.explainability import get_global_feature_importance

importance_df = get_global_feature_importance()

print("\nGlobal SHAP Feature Importance")
print("--------------------------------")

print(importance_df.to_string(index=False))
