
import joblib
import pandas as pd
from pathlib import Path


class PredictionTool:

    def __init__(self, model_path):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {self.model_path}"
            )

        self.model = joblib.load(self.model_path)

        if not hasattr(self.model, "feature_names_in_"):
            raise ValueError(
                "The trained model does not expose feature names."
            )

        self.feature_columns = list(self.model.feature_names_in_)

    def predict(self, input_data):

        if not isinstance(input_data, dict):
            raise ValueError("Prediction input must be a dictionary.")

        missing_columns = [
            col for col in self.feature_columns
            if col not in input_data
        ]

        extra_columns = [
            col for col in input_data
            if col not in self.feature_columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        if extra_columns:
            raise ValueError(
                f"Unexpected features: {extra_columns}"
            )

        input_df = pd.DataFrame(
            [input_data],
            columns=self.feature_columns
        )

        prediction = self.model.predict(input_df)[0]

        if hasattr(prediction, "item"):
            prediction = prediction.item()

        result = {
            "prediction": prediction,
            "prediction_type": (
                "classification"
                if hasattr(self.model, "predict_proba")
                else "regression"
            )
        }

        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(input_df)[0]

            result["probabilities"] = {
                str(label): round(float(probability), 4)
                for label, probability in zip(
                    self.model.classes_,
                    probabilities
                )
            }

        return result
