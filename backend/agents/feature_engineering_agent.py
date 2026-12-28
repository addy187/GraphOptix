
import os
import json
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class FeatureEngineeringAgent:

    def __init__(self, test_size=0.2, random_state=42):

        self.test_size = test_size
        self.random_state = random_state

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.preprocessor = None
        self.problem_type = None
        self.report = {}

    # Detect and convert numeric target values
    def prepare_target(self, target):

        target = target.copy()

        if pd.api.types.is_numeric_dtype(target):
            return pd.to_numeric(target, errors="coerce"), True

        numeric_target = pd.to_numeric(
            target.astype(str).str.strip(),
            errors="coerce"
        )

        valid_original = target.notna().sum()

        if valid_original == 0:
            return target, False

        numeric_ratio = (
            numeric_target.notna().sum() / valid_original
        )

        # Treat predominantly numeric strings as numerical target
        if numeric_ratio >= 0.8:
            return numeric_target, True

        return target, False

    # Detect classification or regression
    def detect_problem_type(self, target, is_numeric):

        if is_numeric:
            if target.nunique() <= 20:
                return "classification"

            return "regression"

        return "classification"

    # Identify ID and name columns
    def identify_id_columns(self, df):

        id_columns = []

        for column in df.columns:

            name = str(column).strip().lower()

            if (
                name in {"id", "sid", "name"}
                or name.endswith("_id")
                or name.startswith("id_")
            ):
                id_columns.append(column)

        return id_columns

    # Main feature engineering pipeline
    def run(self, df, target_column):

        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        df = df.copy()

        original_rows = len(df)

        # Remove duplicate records
        df = df.drop_duplicates().copy()

        # Prepare target
        y, is_numeric = self.prepare_target(
            df[target_column]
        )

        # Remove rows with missing or invalid target
        valid_target_mask = y.notna()

        removed_target_rows = int(
            (~valid_target_mask).sum()
        )

        df = df.loc[valid_target_mask].copy()
        y = y.loc[valid_target_mask]

        if len(df) < 2:
            raise ValueError(
                "Not enough valid rows to perform train-test split."
            )

        if y.nunique() < 2:
            raise ValueError(
                "Target column must contain at least two unique values."
            )

        # Set clean target values
        if is_numeric:
            df[target_column] = pd.to_numeric(
                df[target_column],
                errors="coerce"
            )
            y = df[target_column]

        self.problem_type = self.detect_problem_type(
            y,
            is_numeric
        )

        # Separate features and target
        X = df.drop(columns=[target_column])

        # Remove ID columns
        id_columns = self.identify_id_columns(X)

        if id_columns:
            X = X.drop(columns=id_columns)

        if X.empty:
            raise ValueError(
                "No usable feature columns remain after ID removal."
            )

        # Identify numerical and categorical features
        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns.tolist()

        unsupported_columns = [
            col for col in X.columns
            if col not in numeric_columns + categorical_columns
        ]

        if unsupported_columns:
            raise ValueError(
                f"Unsupported columns: {unsupported_columns}"
            )

        # Stratification only for suitable classification datasets
        stratify_data = None

        if self.problem_type == "classification":

            class_counts = y.value_counts()

            if (
                class_counts.min() >= 2
                and len(class_counts) <= int(
                    len(y) * self.test_size
                )
                and len(class_counts) <= int(
                    len(y) * (1 - self.test_size)
                )
            ):
                stratify_data = y

        # Train-test split
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test
        ) = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify_data
        )

        # Numerical preprocessing
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        # Categorical preprocessing
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        transformers = []

        if numeric_columns:
            transformers.append(
                ("numerical", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

        # Generate report
        self.report = {

            "problem_type": self.problem_type,

            "target_column": target_column,

            "target_numeric": is_numeric,

            "original_rows": original_rows,

            "rows_removed_due_to_invalid_target": removed_target_rows,

            "valid_rows": len(df),

            "id_columns_removed": id_columns,

            "numerical_features": numeric_columns,

            "categorical_features": categorical_columns,

            "training_shape": list(self.X_train.shape),

            "testing_shape": list(self.X_test.shape),

            "preprocessing": "Deferred to model pipeline"
        }

        os.makedirs("reports", exist_ok=True)

        with open(
            "reports/feature_engineering_report.json",
            "w"
        ) as file:

            json.dump(
                self.report,
                file,
                indent=4,
                default=str
            )

        print("\nFeature engineering completed.")

        print("Problem type:", self.problem_type)

        print("Target column:", target_column)

        print("Training shape:", self.X_train.shape)

        print("Testing shape:", self.X_test.shape)

        print("ID columns removed:", id_columns)

        print("Invalid target rows removed:", removed_target_rows)

        return self
