
from backend.data_engine.dataset_intelligence import DatasetIntelligence
from backend.data_engine.data_cleaner import DataCleaningAgent

# Load raw dataset
intelligence = DatasetIntelligence(
    file_path="datasets/raw/sample_customer_data.csv",
    target_column="purchased"
)

data = intelligence.load_data()

print("\nOriginal dataset shape:", data.shape)

# Initialize cleaning agent
cleaner = DataCleaningAgent(data)

# Execute cleaning
cleaned_data, summary = cleaner.clean()

# Display cleaning summary
print("\n========== CLEANING SUMMARY ==========")

for key, value in summary.items():

    print(f"\n{key}:")
    print(value)

# Save results
cleaner.save_results()

print("\nData cleaning pipeline executed successfully!")
