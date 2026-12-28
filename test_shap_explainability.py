
import pandas as pd
import joblib

from backend.agents.feature_engineering_agent import (
    FeatureEngineeringAgent
)

from backend.agents.shap_explainability_agent import (
    SHAPExplainabilityAgent
)


# Load dataset
data = pd.read_csv(
    "datasets/raw/sample_customer_data.csv"
)

# Recreate original train-test split
feature_agent = FeatureEngineeringAgent(
    test_size=0.20,
    random_state=42
)

feature_agent.run(
    df=data,
    target_column="purchased"
)

X_test = feature_agent.X_test

# Load trained model
model = joblib.load(
    "models/best_model.joblib"
)

# Initialize SHAP agent
shap_agent = SHAPExplainabilityAgent(
    model=model,
    X_test=X_test,
    problem_type=feature_agent.problem_type,
    max_samples=100
)

# Run explainability
report = shap_agent.run()

print("\n========== SHAP RESULTS ==========")

print("Model:", report["model"])

print("Samples explained:", report["samples_explained"])

print("Features explained:", report["features_explained"])

print("\nTop 5 features:")

for feature in report["top_features"][:5]:

    print(
        feature["feature"],
        ":",
        round(feature["mean_absolute_shap"], 5)
    )

print("\nSHAP testing completed!")
