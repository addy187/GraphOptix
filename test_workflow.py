
from backend.orchestration.workflow import AutoMLWorkflow


# Initialize complete workflow
automl = AutoMLWorkflow(
    test_size=0.20,
    random_state=42,
    cv_folds=5,
    n_trials=20
)

# Run all agents automatically
results = automl.run(
    file_path="datasets/raw/sample_customer_data.csv",
    target_column="purchased"
)

print("\n========== FINAL WORKFLOW SUMMARY ==========")

print("Status:", results["status"])

print("Problem type:", results["problem_type"])

print(
    "Best model:",
    results["optimizer_report"]["best_model"]
)

print(
    "Evaluation metrics:",
    results["evaluation_report"]["metrics"]
)

print("\nEnd-to-end workflow testing completed!")
