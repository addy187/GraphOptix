
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


class ModelInspectionTool:

    def __init__(self, model_path="models/best_model.joblib"):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.pipeline = joblib.load(self.model_path)
        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.estimator = self.pipeline.named_steps["model"]

    def get_model_coefficients(self):

        if not hasattr(self.estimator, "coef_"):
            return {
                "error": "The selected model does not expose linear coefficients."
            }

        feature_names = self.preprocessor.get_feature_names_out()
        coefficients = np.asarray(self.estimator.coef_).flatten()

        results = []

        for feature, coefficient in zip(feature_names, coefficients):
            results.append({
                "feature": feature.replace("numerical__", ""),
                "coefficient": round(float(coefficient), 6),
                "direction": (
                    "positive" if coefficient > 0
                    else "negative" if coefficient < 0
                    else "zero"
                )
            })

        results.sort(
            key=lambda item: abs(item["coefficient"]),
            reverse=True
        )

        return {
            "model": type(self.estimator).__name__,
            "intercept": round(
                float(np.asarray(self.estimator.intercept_).flatten()[0]),
                6
            ),
            "coefficients": results,
            "interpretation": (
                "Coefficients represent prediction changes per "
                "one-standard-deviation increase in each numerical "
                "feature, holding other transformed features constant."
            )
        }

    def predict_with_contributions(self, input_data):

        if not isinstance(input_data, dict):
            raise TypeError("input_data must be a dictionary.")

        feature_names = list(self.pipeline.feature_names_in_)

        missing_features = [
            feature for feature in feature_names
            if feature not in input_data
        ]

        if missing_features:
            return {
                "error": "Missing required features.",
                "missing_features": missing_features
            }

        row = pd.DataFrame(
            [{feature: input_data[feature] for feature in feature_names}]
        )

        transformed = self.preprocessor.transform(row)

        prediction = float(self.estimator.predict(transformed)[0])

        coefficients = np.asarray(self.estimator.coef_).flatten()
        transformed_values = np.asarray(transformed).flatten()

        contributions = {}

        for feature, value, coefficient in zip(
            feature_names,
            transformed_values,
            coefficients
        ):
            contributions[feature] = round(
                float(value * coefficient), 6
            )

        baseline = float(np.asarray(self.estimator.intercept_).flatten()[0])

        return {
            "prediction": round(prediction, 4),
            "baseline": round(baseline, 4),
            "feature_contributions": contributions,
            "contribution_sum": round(sum(contributions.values()), 6),
            "reconstruction_check": round(
                baseline + sum(contributions.values()), 4
            )
        }
