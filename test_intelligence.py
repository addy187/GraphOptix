
from backend.data_engine.dataset_intelligence import DatasetIntelligence

# Initialize the engine
engine = DatasetIntelligence(
    file_path="datasets/raw/sample_customer_data.csv",
    target_column="purchased"
)

# Generate report
report = engine.generate_report()

# Display results
print("\n========== DATASET INTELLIGENCE REPORT ==========")

for section, details in report.items():

    print(f"\n{section.upper()}")
    print(details)

# Save JSON report
engine.save_report()

print("\nDataset analysis completed!")
