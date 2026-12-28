
import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

# Number of customers
n = 1000

# Generate customer dataset
data = pd.DataFrame({

    "customer_id": range(1, n + 1),

    "age": np.random.randint(18, 70, n),

    "income": np.random.normal(50000, 15000, n),

    "experience": np.random.randint(0, 35, n),

    "education": np.random.choice(
        ["Graduate", "Postgraduate", "School"],
        n
    ),

    "city": np.random.choice(
        ["Delhi", "Mumbai", "Chandigarh", "Pune"],
        n
    ),

    "purchased": np.random.choice(
        [0, 1],
        n,
        p=[0.65, 0.35]
    )
})

# Introduce missing values
data.loc[10:30, "income"] = np.nan

# Introduce duplicate records
data = pd.concat(
    [data, data.iloc[[0, 1, 2]]],
    ignore_index=True
)

# Save dataset
data.to_csv(
    "datasets/raw/sample_customer_data.csv",
    index=False
)

print("Sample dataset created successfully!")
print("Dataset shape:", data.shape)
print("\nFirst five records:")
print(data.head())
