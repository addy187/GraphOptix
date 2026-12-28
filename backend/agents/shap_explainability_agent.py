
import os
import json
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


class SHAPExplainabilityAgent:

    def __init__(
        self,
        model,
        X_test,
        problem_type,
        max_samples=100
    ):

        self.model = model
        self.X_test = X_test.copy()
        self.problem_type = problem_type
        self.max_samples = max_samples

        self.output_dir = "reports/shap_explainability"
        os.makedirs(self.output_dir, exist_ok=True)

        self.preprocessor = self.model.named_steps["preprocessor"]
        self.estimator = self.model.named_steps["model"]

        self.transformed_feature_names = (
            self.preprocessor.get_feature_names_out()
        )

        self.X_transformed = self.preprocessor.transform(
            self.X_test
        )

        if hasattr(self.X_transformed, "toarray"):
            self.X_transformed = self.X_transformed.toarray()

        self.X_transformed = np.asarray(self.X_transformed)

        self.explainer = None
        self.shap_values = None
        self.explanation = None
        self.report = {}

    # --------------------------------------------------
    # Select appropriate SHAP explainer
    # --------------------------------------------------

    def create_explainer(self):

        model_name = self.estimator.__class__.__name__

        tree_models = [
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
            "RandomForestClassifier",
            "RandomForestRegressor",
            "ExtraTreesClassifier",
            "ExtraTreesRegressor",
            "GradientBoostingClassifier",
            "GradientBoostingRegressor",
            "HistGradientBoostingClassifier",
            "HistGradientBoostingRegressor",
            "XGBClassifier",
            "XGBRegressor"
        ]

        if model_name in tree_models:

            self.explainer = shap.TreeExplainer(
                self.estimator
            )

            print("TreeExplainer initialized.")

        elif hasattr(self.estimator, "coef_"):

            background = self.X_transformed[
                :min(50, len(self.X_transformed))
            ]

            self.explainer = shap.LinearExplainer(
                self.estimator,
                background
            )

            print("LinearExplainer initialized.")

        else:

            background = self.X_transformed[
                :min(30, len(self.X_transformed))
            ]

            self.explainer = shap.Explainer(
                self.estimator.predict,
                background,
                algorithm="permutation"
            )

            print("Permutation SHAP Explainer initialized.")

        return self.explainer

    # --------------------------------------------------
    # Calculate global SHAP values
    # --------------------------------------------------

    def calculate_shap_values(self):

        sample_size = min(
            self.max_samples,
            len(self.X_transformed)
        )

        X_sample = self.X_transformed[:sample_size]

        model_name = self.estimator.__class__.__name__

        tree_models = [
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
            "RandomForestClassifier",
            "RandomForestRegressor",
            "ExtraTreesClassifier",
            "ExtraTreesRegressor",
            "GradientBoostingClassifier",
            "GradientBoostingRegressor",
            "HistGradientBoostingClassifier",
            "HistGradientBoostingRegressor",
            "XGBClassifier",
            "XGBRegressor"
        ]

        if model_name not in tree_models and not hasattr(
            self.estimator, "coef_"
        ):

            max_evals = 2 * X_sample.shape[1] + 1

            self.explanation = self.explainer(
                X_sample,
                max_evals=max_evals
            )

        else:

            self.explanation = self.explainer(
                X_sample
            )

        self.shap_values = self.explanation.values

        print("SHAP values calculated successfully.")

        return X_sample

    # --------------------------------------------------
    # Convert SHAP output into 2D array
    # --------------------------------------------------

    def get_shap_array(self):

        values = self.shap_values

        if isinstance(values, list):

            values = (
                values[-1]
                if self.problem_type == "classification"
                else values[0]
            )

        values = np.asarray(values)

        if values.ndim == 3:
            values = values[:, :, -1]

        return values

    # --------------------------------------------------
    # Get SHAP base value
    # --------------------------------------------------

    def get_base_value(self, index=0):

        base_values = np.asarray(
            self.explanation.base_values
        )

        if base_values.ndim == 0:
            return float(base_values)

        if base_values.ndim == 1:
            return float(base_values[index])

        return float(base_values[index, -1])

    # --------------------------------------------------
    # Generate summary plot
    # --------------------------------------------------

    def create_summary_plot(self, X_sample, shap_array):

        shap.summary_plot(
            shap_array,
            X_sample,
            feature_names=self.transformed_feature_names,
            show=False
        )

        plt.title("SHAP Feature Summary")
        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/shap_summary.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # --------------------------------------------------
    # Global feature importance
    # --------------------------------------------------

    def create_bar_plot(self, shap_array):

        mean_importance = np.mean(
            np.abs(shap_array),
            axis=0
        )

        importance_df = pd.DataFrame({
            "feature": self.transformed_feature_names,
            "mean_absolute_shap": mean_importance
        })

        importance_df = importance_df.sort_values(
            by="mean_absolute_shap",
            ascending=False
        )

        importance_df.to_csv(
            f"{self.output_dir}/shap_feature_importance.csv",
            index=False
        )

        top_features = importance_df.head(15)

        plt.figure(figsize=(9, 6))

        plt.barh(
            top_features["feature"],
            top_features["mean_absolute_shap"]
        )

        plt.gca().invert_yaxis()

        plt.xlabel("Mean Absolute SHAP Value")
        plt.title("Global SHAP Feature Importance")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/shap_bar.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        return importance_df

    # --------------------------------------------------
    # Individual waterfall plot
    # --------------------------------------------------

    def create_waterfall_plot(self, X_sample, shap_array):

        explanation = shap.Explanation(
            values=shap_array[0],
            base_values=self.get_base_value(0),
            data=X_sample[0],
            feature_names=self.transformed_feature_names
        )

        shap.plots.waterfall(
            explanation,
            show=False
        )

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/shap_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # --------------------------------------------------
    # NEW: Individual student SHAP explanation
    # --------------------------------------------------

    def explain_individual(self, input_data):

        if not isinstance(input_data, dict):
            raise TypeError(
                "input_data must be a dictionary."
            )

        required_features = list(self.X_test.columns)

        missing_features = [
            feature
            for feature in required_features
            if feature not in input_data
        ]

        if missing_features:

            return {
                "error": "Missing required features.",
                "missing_features": missing_features
            }

        input_df = pd.DataFrame(
            [{
                feature: input_data[feature]
                for feature in required_features
            }]
        )

        # Apply the same fitted preprocessing
        transformed = self.preprocessor.transform(input_df)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(transformed)

        if self.explainer is None:
            self.create_explainer()

        # Calculate SHAP values for this student
        model_name = self.estimator.__class__.__name__

        tree_models = [
            "DecisionTreeClassifier",
            "DecisionTreeRegressor",
            "RandomForestClassifier",
            "RandomForestRegressor",
            "ExtraTreesClassifier",
            "ExtraTreesRegressor",
            "GradientBoostingClassifier",
            "GradientBoostingRegressor",
            "HistGradientBoostingClassifier",
            "HistGradientBoostingRegressor",
            "XGBClassifier",
            "XGBRegressor"
        ]

        if model_name not in tree_models and not hasattr(
            self.estimator, "coef_"
        ):

            individual_explanation = self.explainer(
                transformed,
                max_evals=2 * transformed.shape[1] + 1
            )

        else:

            individual_explanation = self.explainer(
                transformed
            )

        values = np.asarray(
            individual_explanation.values
        )

        if values.ndim == 3:
            values = values[0, :, -1]
        else:
            values = values.reshape(
                -1,
                len(self.transformed_feature_names)
            )[0]

        base_values = np.asarray(
            individual_explanation.base_values
        )

        if base_values.ndim == 0:
            baseline = float(base_values)

        elif base_values.ndim == 1:
            baseline = float(base_values.reshape(-1)[0])

        else:
            baseline = float(base_values.reshape(
                -1,
                base_values.shape[-1]
            )[0, -1])

        prediction = float(
            self.estimator.predict(transformed)[0]
        )

        contributions = []

        for feature, shap_value in zip(
            self.transformed_feature_names,
            values
        ):

            contributions.append({

                "feature": str(feature).replace(
                    "numerical__", ""
                ),

                "shap_value": round(
                    float(shap_value), 6
                ),

                "direction": (
                    "increases prediction"
                    if shap_value > 0
                    else "decreases prediction"
                    if shap_value < 0
                    else "no contribution"
                )
            })

        contributions.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True
        )

        contribution_sum = float(np.sum(values))

        reconstructed_prediction = (
            baseline + contribution_sum
        )

        return {

            "model": self.estimator.__class__.__name__,

            "problem_type": self.problem_type,

            "input_data": input_data,

            "baseline_prediction": round(
                baseline, 6
            ),

            "predicted_value": round(
                prediction, 6
            ),

            "feature_contributions": contributions,

            "shap_contribution_sum": round(
                contribution_sum, 6
            ),

            "reconstructed_prediction": round(
                reconstructed_prediction, 6
            ),

            "reconstruction_difference": round(
                prediction - reconstructed_prediction, 6
            )
        }

    # --------------------------------------------------
    # Main global SHAP execution
    # --------------------------------------------------

    def run(self):

        print("\nStarting SHAP Explainability...")

        if len(self.X_transformed) == 0:

            raise ValueError(
                "No test samples available for SHAP explanation."
            )

        if self.X_transformed.shape[1] == 0:

            raise ValueError(
                "No transformed features available for SHAP."
            )

        self.create_explainer()

        X_sample = self.calculate_shap_values()

        shap_array = self.get_shap_array()

        if shap_array.ndim != 2:

            raise ValueError(
                f"Unexpected SHAP output shape: {shap_array.shape}"
            )

        if shap_array.shape[1] != len(
            self.transformed_feature_names
        ):

            raise ValueError(
                "SHAP values and feature names have different dimensions."
            )

        self.create_summary_plot(
            X_sample,
            shap_array
        )

        importance_df = self.create_bar_plot(
            shap_array
        )

        self.create_waterfall_plot(
            X_sample,
            shap_array
        )

        self.report = {

            "model": self.estimator.__class__.__name__,

            "problem_type": self.problem_type,

            "explainer": self.explainer.__class__.__name__,

            "samples_explained": len(X_sample),

            "features_explained": len(
                self.transformed_feature_names
            ),

            "top_features": importance_df.head(
                15
            ).to_dict(orient="records")
        }

        with open(
            f"{self.output_dir}/shap_report.json",
            "w"
        ) as file:

            json.dump(
                self.report,
                file,
                indent=4
            )

        print("\nSHAP Explainability Completed!")

        print(
            "Top features:",
            self.report["top_features"][:5]
        )

        print(
            "Saved report:",
            f"{self.output_dir}/shap_report.json"
        )

        return self.report
