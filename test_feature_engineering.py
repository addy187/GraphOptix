
import pandas as pd

from backend.agents.feature_engineering_agent import (
    FeatureEngineeringAgent
)

# Load original raw dataset
data = pd.read_csv(
    "datasets/raw/sample_customer_data.csv"
)

# Remove exact duplicate records before splitting
data = data.drop_duplicates().reset_index(drop=True)

print("Dataset shape:", data.shape)

# Initialize Feature Engineering Agent
agent = FeatureEngineeringAgent(
    data=data,
    target_column="purchased",
    test_size=0.20,
    random_state=42
)

# Execute feature engineering
X_train, X_test, y_train, y_test = agent.run()

# Save preprocessing pipeline and report
agent.save_results()

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("\nTraining features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nGenerated feature names:")

for feature in agent.feature_names:
    print("-", feature)

print("\nFeature engineering pipeline completed successfully!")
