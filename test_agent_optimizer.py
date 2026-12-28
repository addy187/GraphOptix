import json
from pathlib import Path

from backend.agents.model_strategy_agent import MLStrategyAgent
from backend.agents.feature_engineering_agent import (
    FeatureEngineeringAgent
)
from backend.automl.hyperparameter_optimizer import (
    HyperparameterOptimizer
)


# Project paths
ROOT = Path(__file__).resolve().parent

dataset_path = (
    ROOT / "datasets" / "processed" / "cleaned_dataset.csv"
)

report_path = ROOT / "reports" / "workflow_summary.json"


# Load existing workflow results
with open(report_path, "r") as file:
    project_context = json.load(file)


# Ask Agent 2 for an optimization strategy
strategy_agent = MLStrategyAgent()

strategy = strategy_agent.generate_strategy(
    project_context=project_context,
    user_objective=(
        "Select suitable classification models and "
        "improve generalisation performance."
    )
)

print("\nAGENT 2 STRATEGY:")
print(json.dumps(strategy, indent=4))


# Load dataset
import pandas as pd

df = pd.read_csv(dataset_path)

target_column = "purchased"


# Prepare training and testing data
feature_agent = FeatureEngineeringAgent(
    test_size=0.2,
    random_state=42
)

feature_agent.run(df, target_column)


# Give Agent 2's decisions to Optuna
optimizer = HyperparameterOptimizer(
    X_train=feature_agent.X_train,
    X_test=feature_agent.X_test,
    y_train=feature_agent.y_train,
    y_test=feature_agent.y_test,
    preprocessor=feature_agent.preprocessor,
    problem_type=feature_agent.problem_type,
    cv_folds=5,
    n_trials=strategy["trials_per_model"],
    model_names=strategy["selected_models"],
    optimization_metric=strategy["optimization_metric"],
    output_dir="experiments/round_001"
)


# Execute the recommended experiments
result = optimizer.run()


print("\n===== AGENT 2 + OPTUNA RESULTS =====")

print("Recommended models:", strategy["selected_models"])
print("Models actually tested:", list(result["model_comparison"].keys()))
print("Best model:", result["best_model"])
print("Test metrics:", result["test_metrics"])