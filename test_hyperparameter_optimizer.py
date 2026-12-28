
import pandas as pd

from backend.agents.feature_engineering_agent import FeatureEngineeringAgent
from backend.automl.hyperparameter_optimizer import HyperparameterOptimizer


# 1. Load dataset
data = pd.read_csv("datasets/raw/sample_customer_data.csv")

# 2. Feature engineering
feature_agent = FeatureEngineeringAgent(
    test_size=0.20,
    random_state=42
)

feature_agent.run(
    df=data,
    target_column="purchased"
)

X_train = feature_agent.X_train
X_test = feature_agent.X_test
y_train = feature_agent.y_train
y_test = feature_agent.y_test

problem_type = feature_agent.problem_type

print("\nDetected problem:", problem_type)

# 3. Multi-model hyperparameter optimization
optimizer = HyperparameterOptimizer(
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    preprocessor=feature_agent.preprocessor,
    problem_type=problem_type,
    cv_folds=5,
    n_trials=20
)

report = optimizer.run()

# 4. Display comparison
print("\n========== TUNED MODEL COMPARISON ==========")

for model_name, metrics in report["model_comparison"].items():

    print(f"\n{model_name}")
    print("Best CV score:", metrics["best_cv_score"])
    print("Best parameters:", metrics["best_parameters"])

# 5. Final winner
print("\n========== FINAL RESULT ==========")

print("Best tuned model:", report["best_model"])

print("\nFinal test metrics:")
print(report["test_metrics"])

print("\nMulti-model optimization completed!")
