
import pandas as pd
import joblib

from backend.agents.feature_engineering_agent import (
    FeatureEngineeringAgent
)

from backend.agents.model_evaluation_agent import (
    ModelEvaluationAgent
)


# 1. Load original dataset
data = pd.read_csv(
    "datasets/raw/sample_customer_data.csv"
)

# 2. Recreate the same train-test split
feature_agent = FeatureEngineeringAgent(
    test_size=0.20,
    random_state=42
)

feature_agent.run(
    df=data,
    target_column="purchased"
)

X_test = feature_agent.X_test
y_test = feature_agent.y_test

# 3. Load the saved optimized model pipeline
model = joblib.load(
    "models/best_model.joblib"
)

# 4. Initialize evaluation agent
evaluation_agent = ModelEvaluationAgent(
    model=model,
    X_test=X_test,
    y_test=y_test,
    problem_type=feature_agent.problem_type
)

# 5. Run evaluation
report = evaluation_agent.run()

# 6. Display results
print("\n========== MODEL EVALUATION RESULTS ==========")

print("\nMetrics:")
print(report["metrics"])

print("\nConfusion Matrix:")
print(report["confusion_matrix"])

print("\nTop 10 Important Features:")

for feature in report["feature_importance"][:10]:
    print(
        feature["feature"],
        ":", round(feature["importance_mean"], 5)
    )

print("\nModel evaluation testing completed!")
