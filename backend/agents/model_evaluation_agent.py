
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.inspection import permutation_importance


class ModelEvaluationAgent:

    def __init__(
        self,
        model,
        X_test,
        y_test,
        problem_type
    ):

        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.problem_type = problem_type

        self.predictions = None
        self.probabilities = None
        self.report = {}

        self.output_dir = "reports/model_evaluation"
        os.makedirs(self.output_dir, exist_ok=True)

    def evaluate_classification(self):

        y_true = self.y_test
        y_pred = self.predictions

        metrics = {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "precision_macro": float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            ),
            "f1_macro": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            )
        }

        # Classification report
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(7, 5))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title("Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/confusion_matrix.png",
            dpi=300
        )

        plt.close()

        # ROC-AUC and precision-recall curves
        auc_score = None

        if hasattr(self.model, "predict_proba"):

            self.probabilities = self.model.predict_proba(
                self.X_test
            )

            classes = self.model.classes_

            try:

                if len(classes) == 2:

                    auc_score = roc_auc_score(
                        y_true,
                        self.probabilities[:, 1]
                    )

                    fig, ax = plt.subplots(figsize=(7, 5))

                    RocCurveDisplay.from_predictions(
                        y_true,
                        self.probabilities[:, 1],
                        ax=ax
                    )

                    ax.set_title("ROC Curve")
                    plt.tight_layout()

                    plt.savefig(
                        f"{self.output_dir}/roc_curve.png",
                        dpi=300
                    )

                    plt.close()

                    fig, ax = plt.subplots(figsize=(7, 5))

                    PrecisionRecallDisplay.from_predictions(
                        y_true,
                        self.probabilities[:, 1],
                        ax=ax
                    )

                    ax.set_title("Precision-Recall Curve")
                    plt.tight_layout()

                    plt.savefig(
                        f"{self.output_dir}/precision_recall_curve.png",
                        dpi=300
                    )

                    plt.close()

                else:

                    auc_score = roc_auc_score(
                        y_true,
                        self.probabilities,
                        multi_class="ovr",
                        average="macro",
                        labels=classes
                    )

            except ValueError as error:

                print("ROC-AUC could not be calculated:", error)

        metrics["roc_auc"] = (
            float(auc_score)
            if auc_score is not None
            else None
        )

        self.report = {
            "problem_type": "classification",
            "metrics": metrics,
            "classification_report": report,
            "confusion_matrix": cm.tolist()
        }

    def evaluate_regression(self):

        y_true = self.y_test
        y_pred = self.predictions

        metrics = {
            "r2": float(
                r2_score(y_true, y_pred)
            ),
            "mae": float(
                mean_absolute_error(y_true, y_pred)
            ),
            "rmse": float(
                np.sqrt(
                    mean_squared_error(y_true, y_pred)
                )
            )
        }

        # Actual vs predicted plot
        fig, ax = plt.subplots(figsize=(7, 5))

        ax.scatter(
            y_true,
            y_pred,
            alpha=0.6
        )

        minimum = min(
            np.min(y_true),
            np.min(y_pred)
        )

        maximum = max(
            np.max(y_true),
            np.max(y_pred)
        )

        ax.plot(
            [minimum, maximum],
            [minimum, maximum],
            linestyle="--"
        )

        ax.set_xlabel("Actual Values")
        ax.set_ylabel("Predicted Values")
        ax.set_title("Actual vs Predicted")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/actual_vs_predicted.png",
            dpi=300
        )

        plt.close()

        # Residual plot
        residuals = np.asarray(y_true) - np.asarray(y_pred)

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.scatter(
            y_pred,
            residuals,
            alpha=0.6
        )

        ax.axhline(
            y=0,
            linestyle="--"
        )

        ax.set_xlabel("Predicted Values")
        ax.set_ylabel("Residuals")
        ax.set_title("Residual Plot")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/residual_plot.png",
            dpi=300
        )

        plt.close()

        self.report = {
            "problem_type": "regression",
            "metrics": metrics
        }

    def calculate_feature_importance(self):

        scoring = (
            "f1_macro"
            if self.problem_type == "classification"
            else "neg_root_mean_squared_error"
        )

        result = permutation_importance(
            self.model,
            self.X_test,
            self.y_test,
            n_repeats=10,
            random_state=42,
            scoring=scoring,
            n_jobs=1
        )

        importance = pd.DataFrame({
            "feature": self.X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std
        })

        importance = importance.sort_values(
            by="importance_mean",
            ascending=False
        )

        importance.to_csv(
            f"{self.output_dir}/feature_importance.csv",
            index=False
        )

        top_features = importance.head(15)

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            top_features["feature"],
            top_features["importance_mean"],
            xerr=top_features["importance_std"]
        )

        ax.invert_yaxis()

        ax.set_xlabel("Permutation Importance")
        ax.set_title("Top Feature Importances")

        plt.tight_layout()

        plt.savefig(
            f"{self.output_dir}/feature_importance.png",
            dpi=300
        )

        plt.close()

        self.report["feature_importance"] = (
            importance.to_dict(orient="records")
        )

    def run(self):

        print("\nStarting Model Evaluation...")

        self.predictions = self.model.predict(
            self.X_test
        )

        if self.problem_type == "classification":

            self.evaluate_classification()

        elif self.problem_type == "regression":

            self.evaluate_regression()

        else:

            raise ValueError(
                f"Unsupported problem type: {self.problem_type}"
            )

        print("Calculating feature importance...")

        self.calculate_feature_importance()

        report_path = (
            f"{self.output_dir}/evaluation_report.json"
        )

        with open(report_path, "w") as file:

            json.dump(
                self.report,
                file,
                indent=4
            )

        print("\nModel Evaluation Completed!")
        print("Evaluation metrics:", self.report["metrics"])
        print("Saved evaluation report:", report_path)

        return self.report
