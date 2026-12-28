
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


class EDAAgent:

    def __init__(self, data, target_column=None):

        self.data = data.copy()
        self.target_column = target_column

        self.report = {}

        Path("reports/eda").mkdir(
            parents=True,
            exist_ok=True
        )

    def get_id_columns(self):

        id_columns = []

        for column in self.data.columns:

            name = str(column).lower()

            if (
                name == "id"
                or name.endswith("_id")
                or name.startswith("id_")
            ):
                id_columns.append(column)

        return id_columns

    # 1. Generate descriptive statistics
    def descriptive_analysis(self):

        numerical = self.data.select_dtypes(
            include=np.number
        )

        self.report["descriptive_statistics"] = (
            numerical.describe().round(2).to_dict()
        )

        print("\nDescriptive statistics generated.")

    # 2. Analyze correlations
   
    def correlation_analysis(self):

        id_columns = self.get_id_columns()

        numerical = self.data.select_dtypes(
            include=np.number
        ).drop(columns=id_columns, errors="ignore")

        if numerical.shape[1] < 2:
            return

        correlation = numerical.corr()

        self.report["correlations"] = (
            correlation.round(3).to_dict()
        )

        plt.figure(figsize=(9, 6))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Feature Correlation Heatmap")

        plt.tight_layout()

        plt.savefig(
            "reports/eda/correlation_heatmap.png"
        )

        plt.close()

        print("Correlation analysis completed.")

    # 3. Numerical distributions
    
    def numerical_analysis(self):

        id_columns = self.get_id_columns()

        numerical = self.data.select_dtypes(
            include=np.number
        ).drop(columns=id_columns, errors="ignore")

        if self.target_column in numerical.columns:
            numerical = numerical.drop(
                columns=[self.target_column]
            )

        for column in numerical.columns:

            plt.figure(figsize=(7, 4))

            sns.histplot(
                self.data[column].dropna(),
                kde=True
            )

            plt.title(f"Distribution of {column}")

            plt.tight_layout()

            plt.savefig(
                f"reports/eda/{column}_distribution.png"
            )

            plt.close()

        print("Numerical distributions generated.")


    # 4. Categorical analysis
    def categorical_analysis(self):

        categorical = self.data.select_dtypes(
            include=["object", "category", "bool", "string"]
        )

        for column in categorical.columns:

            counts = self.data[column].value_counts(
                dropna=False
            )

            self.report.setdefault(
                "categorical_distributions", {}
            )[column] = counts.to_dict()

            plt.figure(figsize=(8, 5))

            sns.countplot(
                data=self.data,
                x=column,
                order=counts.index
            )

            plt.title(f"Distribution of {column}")

            plt.xticks(rotation=30)

            plt.tight_layout()

            plt.savefig(
                f"reports/eda/{column}_distribution.png"
            )

            plt.close()

        print("Categorical analysis completed.")

    # 5. Target variable analysis
    def target_analysis(self):

        if self.target_column is None:
            return

        if self.target_column not in self.data.columns:
            raise ValueError("Target column not found")

        target = self.data[self.target_column]

        self.report["target_analysis"] = {
            "column": self.target_column,
            "unique_values": int(target.nunique()),
            "distribution": target.value_counts(
                dropna=False
            ).to_dict()
        }

        plt.figure(figsize=(7, 4))

        sns.countplot(
            x=target.astype(str)
        )

        plt.title(
            f"Target Distribution: {self.target_column}"
        )

        plt.tight_layout()

        plt.savefig(
            "reports/eda/target_distribution.png"
        )

        plt.close()

        print("Target analysis completed.")

    # 6. Generate observations
   
    def generate_insights(self):

        insights = []

        # Identify ID columns
        id_columns = self.get_id_columns()

        if id_columns:

            insights.append(
                f"Identifier columns detected: {id_columns}. "
                "These should generally be excluded from model features."
            )

        # Missing value analysis
        for column in self.data.columns:

            missing = self.data[column].isnull().sum()

            if missing > 0:

                insights.append(
                    f"{column} contains {missing} missing values."
                )

        # Target distribution analysis
        if self.target_column is not None:

            target = self.data[self.target_column]

            distribution = target.value_counts(
                normalize=True,
                dropna=False
            )

            majority_share = distribution.max()

            insights.append(
                f"Target '{self.target_column}' has "
                f"{target.nunique()} unique values."
            )

            if majority_share >= 0.80:

                insights.append(
                    "Significant target class imbalance detected."
                )

            elif majority_share >= 0.65:

                insights.append(
                    "Moderate target class imbalance detected. "
                    "Consider evaluating F1-score and recall."
                )

            else:

                insights.append(
                    "Target classes are reasonably balanced."
                )

        # Correlation analysis
        numerical = self.data.select_dtypes(
            include=np.number
        ).drop(columns=id_columns, errors="ignore")

        if self.target_column in numerical.columns:

            numerical = numerical.drop(
                columns=[self.target_column]
            )

        for column in numerical.columns:

            if self.target_column is None:
                continue

            if (
                pd.api.types.is_numeric_dtype(
                    self.data[self.target_column]
                )
            ):

                corr = self.data[column].corr(
                    self.data[self.target_column]
                )

                if pd.notna(corr):

                    if abs(corr) >= 0.7:

                        insights.append(
                            f"{column} has a strong linear "
                            f"relationship with target: {corr:.2f}"
                        )

                    elif abs(corr) < 0.1:

                        insights.append(
                            f"{column} has very weak linear "
                            f"correlation with target: {corr:.2f}"
                        )

        # Distribution skewness
        for column in numerical.columns:

            skewness = self.data[column].skew()

            if pd.notna(skewness) and abs(skewness) > 1:

                insights.append(
                    f"{column} has a highly skewed distribution "
                    f"(skewness: {skewness:.2f})."
                )

        self.report["automated_insights"] = insights

        return insights


    # 7. Run complete EDA
    def run_analysis(self):

        print("\nStarting EDA Agent...")

        self.descriptive_analysis()

        self.correlation_analysis()

        self.numerical_analysis()

        self.categorical_analysis()

        self.target_analysis()

        insights = self.generate_insights()

        print("\nEDA completed!")

        for insight in insights:
            print("-", insight)

        return self.report
