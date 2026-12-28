
import pandas as pd

from backend.agents.feature_engineering_agent import FeatureEngineeringAgent
from backend.automl.model_selection_agent import ModelSelectionAgent


# Load dataset
data = pd.read_csv("datasets/raw/sample_customer_data.csv")

# Feature engineering
feature_agent = FeatureEngineeringAgent(
    test_size=0.20,
    random_state=42
)

feature_agent.run(
    df=data,
    target_column="purchased"
)

# Get raw training and testing data
X_train = feature_agent.X_train
X_test = feature_agent.X_test
y_train = feature_agent.y_train
y_test = feature_agent.y_test

problem_type = feature_agent.problem_type

print("\nDetected problem:", problem_type)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# Initialize model selection agent
model_agent = ModelSelectionAgent(
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    problem_type=problem_type,
    preprocessor=feature_agent.preprocessor,
    cv_folds=5
)

# Execute automated model selection
report = model_agent.run()

print("\n========== FINAL MODEL COMPARISON ==========")

for model_name, metrics in report["model_comparison"].items():
    print(f"\n{model_name}")
    print(metrics)

print("\nSelected model:", report["best_model"])

print("\nFinal test metrics:")
print(report["test_metrics"])

print("\nAutomated model selection completed!")
