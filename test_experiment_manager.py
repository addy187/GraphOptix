from backend.automl.experiment_manager import ExperimentManager

manager = ExperimentManager()

result = manager.compare_round(
    "experiments/round_001"
)

print("\n===== EXPERIMENT MANAGER RESULT =====")
print("Round:", result["round"])
print("Best model:", result["best_model"])
print("CV score:", result["cv_score"])
print("Promoted:", result["promoted"])
print("\nExperiment history:")
print(manager.load_history())
print("\n===== TESTING ROUND 2 =====")

result = manager.compare_round(
    "experiments/round_001"
)

print("Round:", result["round"])
print("CV score:", result["cv_score"])
print("Promoted:", result["promoted"])