
import pandas as pd
import numpy as np
import json
from pathlib import Path


class DatasetIntelligence:

    def __init__(self, file_path, target_column=None):

        self.file_path = Path(file_path)
        self.target_column = target_column
        self.data = None
        self.report = {}

    # Load CSV or Excel dataset
    def load_data(self):

        extension = self.file_path.suffix.lower()

        if extension == ".csv":
            self.data = pd.read_csv(self.file_path)

        elif extension in [".xlsx", ".xls"]:
            self.data = pd.read_excel(self.file_path)

        else:
            raise ValueError("Unsupported file format")

        if self.data.empty:
            raise ValueError("Dataset is empty")

        print("\nDataset loaded successfully!")
        print("Dataset shape:", self.data.shape)

        return self.data

    # Analyze dataset structure
    def analyze_structure(self):

        df = self.data

        numerical = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical = df.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        datetime_columns = df.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

        self.report["structure"] = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "datetime_columns": datetime_columns
        }

    # Analyze missing values
    def analyze_missing_values(self):

        missing = self.data.isnull().sum()

        missing_report = {}

        for column, count in missing.items():

            if count > 0:

                missing_report[column] = {
                    "count": int(count),
                    "percentage": round(
                        count / len(self.data) * 100, 2
                    )
                }

        self.report["missing_values"] = missing_report

    # Analyze duplicate records
    def analyze_duplicates(self):

        duplicates = self.data.duplicated().sum()

        self.report["duplicates"] = {
            "count": int(duplicates),
            "percentage": round(
                duplicates / len(self.data) * 100, 2
            )
        }

    # Identify possible ID columns
    def identify_id_columns(self):

        id_columns = []

        for column in self.data.columns:

            name = str(column).lower()
            values = self.data[column]

            name_suggests_id = (
                name == "id"
                or name.endswith("_id")
                or name.startswith("id_")
            )

            if name_suggests_id:
                id_columns.append(column)

            elif (
                values.nunique(dropna=True) == len(self.data)
                and not pd.api.types.is_numeric_dtype(values)
            ):
                id_columns.append(column)

        self.report["potential_id_columns"] = id_columns

    # Analyze target variable
    def analyze_target(self):

        if self.target_column is None:

            self.report["target_analysis"] = {
                "status": "Target column not provided",
                "problem_type": "Unknown"
            }

            return

        if self.target_column not in self.data.columns:

            raise ValueError(
                f"Target column '{self.target_column}' not found"
            )

        target = self.data[self.target_column]

        unique_values = target.nunique(dropna=True)

        if pd.api.types.is_numeric_dtype(target):

            if unique_values <= 20:
                problem_type = "Classification (possible)"
            else:
                problem_type = "Regression (possible)"

        else:
            problem_type = "Classification"

        self.report["target_analysis"] = {
            "target_column": self.target_column,
            "problem_type": problem_type,
            "unique_values": int(unique_values),
            "missing_values": int(target.isnull().sum())
        }

    # Generate complete intelligence report
    def generate_report(self):

        if self.data is None:
            self.load_data()

        self.analyze_structure()
        self.analyze_missing_values()
        self.analyze_duplicates()
        self.identify_id_columns()
        self.analyze_target()

        self.report["data_quality"] = {

            "total_missing_values": int(
                self.data.isnull().sum().sum()
            ),

            "total_duplicates": int(
                self.data.duplicated().sum()
            ),

            "completely_empty_columns": self.data.columns[
                self.data.isnull().all()
            ].tolist()
        }

        return self.report

    # Save JSON report
    def save_report(self, output_path="reports/dataset_report.json"):

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(output_path, "w") as file:

            json.dump(
                self.report,
                file,
                indent=4,
                default=str
            )

        print("\nReport saved successfully!")
        print("Location:", output_path)
