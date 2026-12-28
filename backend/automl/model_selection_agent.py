
import os
import json
import joblib
import numpy as np

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold,
    KFold
)

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


class ModelSelectionAgent:

    def __init__(
        self,
        X_train,
        X_test,
        y_train,
        y_test,
        problem_type,
        preprocessor,
        cv_folds=5
    ):

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.problem_type = problem_type
        self.preprocessor = preprocessor
        self.cv_folds = cv_folds

        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None

    def get_models(self):

        if self.problem_type == "classification":

            return {
                "Dummy Classifier": DummyClassifier(
                    strategy="most_frequent"
                ),
                "Logistic Regression": LogisticRegression(
                    max_iter=2000
                ),
                "Decision Tree": DecisionTreeClassifier(
                    random_state=42
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),
                "Extra Trees": ExtraTreesClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1
                ),
                "Hist Gradient Boosting": HistGradientBoostingClassifier(
                    random_state=42
                ),
                "SVC": SVC(),
                "KNN": KNeighborsClassifier()
            }

        return {
            "Dummy Regressor": DummyRegressor(),
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),
            "Extra Trees": ExtraTreesRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),
            "Hist Gradient Boosting": HistGradientBoostingRegressor(
                random_state=42
            ),
            "SVR": SVR(),
            "KNN": KNeighborsRegressor()
        }

    def build_pipeline(self, model):

        return Pipeline([
            ("preprocessor", clone(self.preprocessor)),
            ("model", clone(model))
        ])

    def run(self):

        os.makedirs("models", exist_ok=True)
        os.makedirs("reports", exist_ok=True)

        self.models = self.get_models()

        if self.problem_type == "classification":

            cv = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=42
            )

            scoring = {
                "accuracy": "accuracy",
                "precision": "precision_macro",
                "recall": "recall_macro",
                "f1": "f1_macro"
            }

        else:

            cv = KFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=42
            )

            scoring = {
                "r2": "r2",
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error"
            }

        print("\nStarting leakage-safe model comparison...")

        for name, model in self.models.items():

            print(f"\nEvaluating {name}...")

            pipeline = self.build_pipeline(model)

            try:

                scores = cross_validate(
                    pipeline,
                    self.X_train,
                    self.y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=1,
                    error_score="raise"
                )

                if self.problem_type == "classification":

                    metrics = {
                        "accuracy": float(np.mean(scores["test_accuracy"])),
                        "precision_macro": float(np.mean(scores["test_precision"])),
                        "recall_macro": float(np.mean(scores["test_recall"])),
                        "f1_macro": float(np.mean(scores["test_f1"]))
                    }

                else:

                    metrics = {
                        "r2": float(np.mean(scores["test_r2"])),
                        "mae": float(-np.mean(scores["test_mae"])),
                        "rmse": float(-np.mean(scores["test_rmse"]))
                    }

                self.results[name] = metrics

                print(metrics)

            except Exception as error:

                print(f"Could not evaluate {name}: {error}")

        if not self.results:
            raise RuntimeError("No models completed evaluation.")

        if self.problem_type == "classification":

            self.best_model_name = max(
                self.results,
                key=lambda name: self.results[name]["f1_macro"]
            )

        else:

            self.best_model_name = min(
                self.results,
                key=lambda name: self.results[name]["rmse"]
            )

        selected_estimator = self.models[self.best_model_name]

        # Fit complete pipeline on training data
        self.best_model = self.build_pipeline(selected_estimator)

        self.best_model.fit(
            self.X_train,
            self.y_train
        )

        # Evaluate untouched test data
        predictions = self.best_model.predict(self.X_test)

        if self.problem_type == "classification":

            test_metrics = {
                "accuracy": float(
                    accuracy_score(self.y_test, predictions)
                ),
                "precision_macro": float(
                    precision_score(
                        self.y_test,
                        predictions,
                        average="macro",
                        zero_division=0
                    )
                ),
                "recall_macro": float(
                    recall_score(
                        self.y_test,
                        predictions,
                        average="macro",
                        zero_division=0
                    )
                ),
                "f1_macro": float(
                    f1_score(
                        self.y_test,
                        predictions,
                        average="macro",
                        zero_division=0
                    )
                )
            }

        else:

            mse = mean_squared_error(self.y_test, predictions)

            test_metrics = {
                "r2": float(r2_score(self.y_test, predictions)),
                "mae": float(mean_absolute_error(self.y_test, predictions)),
                "rmse": float(np.sqrt(mse))
            }

        # Save complete preprocessing + model pipeline
        joblib.dump(
            self.best_model,
            "models/best_model.joblib"
        )

        report = {
            "problem_type": self.problem_type,
            "best_model": self.best_model_name,
            "model_comparison": self.results,
            "test_metrics": test_metrics,
            "cross_validation": {
                "folds": self.cv_folds,
                "preprocessing_inside_each_fold": True
            }
        }

        with open(
            "reports/model_comparison_report.json",
            "w"
        ) as file:

            json.dump(report, file, indent=4)

        print("\nBest model:", self.best_model_name)
        print("Final test metrics:", test_metrics)
        print("Complete pipeline saved successfully.")

        return report
