
import pandas as pd
import json

from backend.agents.eda_agent import EDAAgent

# Load cleaned dataset
data = pd.read_csv(
    "datasets/processed/cleaned_dataset.csv"
)

# Initialize EDA Agent
eda = EDAAgent(
    data=data,
    target_column="purchased"
)

# Run complete analysis
report = eda.run_analysis()

# Save report
with open("reports/eda/eda_report.json", "w") as file:

    json.dump(
        report,
        file,
        indent=4,
        default=str
    )

print("\nEDA report saved successfully!")
