
from backend.orchestration.workflow import AutoMLWorkflow

workflow = AutoMLWorkflow(
    test_size=0.2,
    random_state=42,
    cv_folds=3,
    n_trials=5,
    max_rounds=2
)

result = workflow.run(
    file_path="datasets/raw/sample_customer_data.csv",
    target_column="purchased"
)

print("\n========== FINAL TEST RESULTS ==========")

print("Status:", result["status"])
print("Problem type:", result["problem_type"])
print("Best experiment:", result["best_experiment"])
print("Review decision:", result["review_decision"])
print("Experiment history:", result["experiment_history"])
