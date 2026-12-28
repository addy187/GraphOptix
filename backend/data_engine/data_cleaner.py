
import pandas as pd
import numpy as np
import json

from pathlib import Path


class DataCleaningAgent:

    def __init__(self, data, target_column=None):

        self.data = data.copy()
        self.target_column = target_column

        self.original_shape = self.data.shape
        self.cleaning_log = []

    # Record cleaning operations
    def log_action(self, action, details):

        self.cleaning_log.append({
            "action": action,
            "details": details
        })

    # Remove rows with missing target values
    def remove_missing_target_rows(self):

        if self.target_column is None:
            return

        if self.target_column not in self.data.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found."
            )

        missing_count = int(
            self.data[self.target_column].isnull().sum()
        )

        if missing_count > 0:

            self.data.dropna(
                subset=[self.target_column],
                inplace=True
            )

            self.log_action(
                "Remove missing target rows",
                {
                    "target_column": self.target_column,
                    "rows_removed": missing_count
                }
            )

        if self.data.empty:
            raise ValueError(
                "No rows remain after removing missing target values."
            )

    # Remove completely empty columns
    def remove_empty_columns(self):

        empty_columns = self.data.columns[
            self.data.isnull().all()
        ].tolist()

        if empty_columns:

            self.data.drop(
                columns=empty_columns,
                inplace=True
            )

            self.log_action(
                "Remove empty columns",
                empty_columns
            )

    # Remove duplicate records
    def remove_duplicates(self):

        before = len(self.data)

        self.data.drop_duplicates(
            inplace=True
        )

        removed = before - len(self.data)

        self.log_action(
            "Duplicate removal",
            {"records_removed": int(removed)}
        )

    # Handle missing numerical feature values
    def handle_numerical_missing(self):

        numerical_columns = self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

        for column in numerical_columns:

            if column == self.target_column:
                continue

            missing_count = int(
                self.data[column].isnull().sum()
            )

            if missing_count > 0:

                median_value = self.data[column].median()

                self.data[column] = self.data[column].fillna(
                    median_value
                )

                self.log_action(
                    "Numerical imputation",
                    {
                        "column": column,
                        "method": "Median",
                        "missing_values_filled": missing_count
                    }
                )

    # Handle missing categorical feature values
    def handle_categorical_missing(self):

        categorical_columns = self.data.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        for column in categorical_columns:

            if column == self.target_column:
                continue

            missing_count = int(
                self.data[column].isnull().sum()
            )

            if missing_count > 0:

                mode_values = self.data[column].mode(
                    dropna=True
                )

                if not mode_values.empty:
                    fill_value = mode_values.iloc[0]
                else:
                    fill_value = "Unknown"

                self.data[column] = self.data[column].fillna(
                    fill_value
                )

                self.log_action(
                    "Categorical imputation",
                    {
                        "column": column,
                        "method": "Mode",
                        "missing_values_filled": missing_count
                    }
                )

    # Detect outliers using IQR
    def detect_outliers(self):

        outlier_report = {}

        numerical_columns = self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

        for column in numerical_columns:

            values = self.data[column].dropna()

            if len(values) < 4:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_count = int(
                (
                    (values < lower_bound)
                    | (values > upper_bound)
                ).sum()
            )

            outlier_report[column] = {
                "outlier_count": outlier_count,
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound)
            }

        self.log_action(
            "Outlier detection",
            outlier_report
        )

        return outlier_report

    # Execute complete cleaning pipeline
    def clean(self):

        print("\nStarting automated data cleaning...")

        # Target validation and missing target removal
        self.remove_missing_target_rows()

        # General cleaning
        self.remove_empty_columns()

        self.remove_duplicates()

        # Feature missing-value handling
        self.handle_numerical_missing()

        self.handle_categorical_missing()

        # Outlier detection
        outliers = self.detect_outliers()

        print("\nCleaning completed!")

        summary = {

            "original_shape": self.original_shape,

            "cleaned_shape": self.data.shape,

            "missing_values_remaining": int(
                self.data.isnull().sum().sum()
            ),

            "duplicate_records_remaining": int(
                self.data.duplicated().sum()
            ),

            "outlier_report": outliers,

            "cleaning_log": self.cleaning_log
        }

        return self.data, summary

    # Save cleaned dataset and audit report
    def save_results(
        self,
        output_path="datasets/processed/cleaned_dataset.csv",
        report_path="reports/cleaning_report.json"
    ):

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        Path(report_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.data.to_csv(
            output_path,
            index=False
        )

        with open(report_path, "w") as file:

            json.dump(
                {
                    "cleaning_log": self.cleaning_log,
                    "final_shape": self.data.shape,
                    "missing_values_remaining": int(
                        self.data.isnull().sum().sum()
                    ),
                    "duplicates_remaining": int(
                        self.data.duplicated().sum()
                    )
                },
                file,
                indent=4,
                default=str
            )

        print("\nCleaned dataset saved:", output_path)

        print("Cleaning report saved:", report_path)