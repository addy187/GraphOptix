
import os
import json
import joblib
import optuna
import numpy as np

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    KFold,
    cross_val_score
)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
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


class HyperparameterOptimizer:

    def __init__(
    self,
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor,
    problem_type,
    cv_folds=5,
    n_trials=20,
    model_names=None,
    optimization_metric=None,
    output_dir=None
):

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.preprocessor = preprocessor
        self.problem_type = problem_type
        self.cv_folds = cv_folds
        self.n_trials = n_trials
        self.model_names = model_names

        self.optimization_metric = optimization_metric or (
            "f1_macro"
            if problem_type == "classification"
            else "rmse"
        )
        self.output_dir = output_dir

        self.studies = {}
        self.best_estimators = {}
        self.comparison = {}

        self.best_model = None
        self.best_model_name = None

    def get_model_names(self):

        if self.problem_type == "classification":
            return [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "Extra Trees",
                "Hist Gradient Boosting",
                "KNN"
            ]

        return [
            "Ridge Regression",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Hist Gradient Boosting",
            "KNN"
        ]

    def build_model(self, trial, model_name):

        if self.problem_type == "classification":

            if model_name == "Logistic Regression":

                return LogisticRegression(
                    alpha=trial.suggest_float(
                        "alpha", 0.01, 1000, log=True
                    ),
                    class_weight=trial.suggest_categorical(
                        "class_weight", [None, "balanced"]
                    ),
                    max_iter=2000,
                    random_state=42
                )

            if model_name == "Decision Tree":

                return DecisionTreeClassifier(
                    criterion=trial.suggest_categorical(
                        "criterion", ["gini", "entropy", "log_loss"]
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 3, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", [None, "sqrt", "log2"]
                    ),
                    random_state=42
                )

            if model_name == "Random Forest":

                return RandomForestClassifier(
                    n_estimators=trial.suggest_int(
                        "n_estimators", 100, 300, step=50
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", ["sqrt", "log2", None]
                    ),
                    class_weight=trial.suggest_categorical(
                        "class_weight", [None, "balanced"]
                    ),
                    random_state=42,
                    n_jobs=1
                )

            if model_name == "Extra Trees":

                return ExtraTreesClassifier(
                    n_estimators=trial.suggest_int(
                        "n_estimators", 100, 300, step=50
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", ["sqrt", "log2", None]
                    ),
                    class_weight=trial.suggest_categorical(
                        "class_weight", [None, "balanced"]
                    ),
                    random_state=42,
                    n_jobs=1
                )

            if model_name == "Hist Gradient Boosting":

                return HistGradientBoostingClassifier(
                    learning_rate=trial.suggest_float(
                        "learning_rate", 0.01, 0.3, log=True
                    ),
                    max_iter=trial.suggest_int(
                        "max_iter", 50, 200, step=25
                    ),
                    max_leaf_nodes=trial.suggest_int(
                        "max_leaf_nodes", 10, 50
                    ),
                    l2_regularization=trial.suggest_float(
                        "l2_regularization", 0.0, 5.0
                    ),
                    random_state=42
                )

            if model_name == "KNN":

                return KNeighborsClassifier(
                    n_neighbors=trial.suggest_int(
                        "n_neighbors", 3, 25
                    ),
                    weights=trial.suggest_categorical(
                        "weights", ["uniform", "distance"]
                    ),
                    p=trial.suggest_int("p", 1, 2)
                )

        else:

            if model_name == "Ridge Regression":

                return Ridge(
                    alpha=trial.suggest_float(
                        "alpha", 0.001, 100, log=True
                    )
                )

            if model_name == "Decision Tree":

                return DecisionTreeRegressor(
                    criterion=trial.suggest_categorical(
                        "criterion",
                        [
                            "squared_error",
                            "friedman_mse",
                            "absolute_error"
                        ]
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 3, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", [None, "sqrt", "log2"]
                    ),
                    random_state=42
                )

            if model_name == "Random Forest":

                return RandomForestRegressor(
                    n_estimators=trial.suggest_int(
                        "n_estimators", 100, 300, step=50
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", ["sqrt", "log2", None]
                    ),
                    random_state=42,
                    n_jobs=1
                )

            if model_name == "Extra Trees":

                return ExtraTreesRegressor(
                    n_estimators=trial.suggest_int(
                        "n_estimators", 100, 300, step=50
                    ),
                    max_depth=trial.suggest_categorical(
                        "max_depth", [None, 5, 10, 15, 20, 30]
                    ),
                    min_samples_split=trial.suggest_int(
                        "min_samples_split", 2, 20
                    ),
                    min_samples_leaf=trial.suggest_int(
                        "min_samples_leaf", 1, 10
                    ),
                    max_features=trial.suggest_categorical(
                        "max_features", ["sqrt", "log2", None]
                    ),
                    random_state=42,
                    n_jobs=1
                )

            if model_name == "Hist Gradient Boosting":

                return HistGradientBoostingRegressor(
                    learning_rate=trial.suggest_float(
                        "learning_rate", 0.01, 0.3, log=True
                    ),
                    max_iter=trial.suggest_int(
                        "max_iter", 50, 200, step=25
                    ),
                    max_leaf_nodes=trial.suggest_int(
                        "max_leaf_nodes", 10, 50
                    ),
                    l2_regularization=trial.suggest_float(
                        "l2_regularization", 0.0, 5.0
                    ),
                    random_state=42
                )

            if model_name == "KNN":

                return KNeighborsRegressor(
                    n_neighbors=trial.suggest_int(
                        "n_neighbors", 3, 25
                    ),
                    weights=trial.suggest_categorical(
                        "weights", ["uniform", "distance"]
                    ),
                    p=trial.suggest_int("p", 1, 2)
                )

        raise ValueError(f"Unknown model: {model_name}")

    def build_pipeline(self, estimator):

        return Pipeline([
            ("preprocessor", clone(self.preprocessor)),
            ("model", estimator)
        ])

    def objective(self, trial, model_name, cv):

        estimator = self.build_model(trial, model_name)
        pipeline = self.build_pipeline(estimator)

        metric_mapping = {
            "f1_macro": "f1_macro",
            "accuracy": "accuracy",
            "roc_auc": "roc_auc",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        }

        scoring = metric_mapping[self.optimization_metric]

        scores = cross_val_score(
            pipeline,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        score = float(np.mean(scores))

        if self.optimization_metric in ["rmse", "mae"]:
            score = -score

        return score
    def optimize_model(self, model_name, cv):

        direction = (
            "minimize"
            if self.optimization_metric in ["rmse", "mae"]
            else "maximize"
        )

        study = optuna.create_study(
            direction=direction,
            study_name=f"AutoDataScientist_{model_name.replace(' ', '_')}",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        study.optimize(
            lambda trial: self.objective(trial, model_name, cv),
            n_trials=self.n_trials
        )

        best_trial = study.best_trial

        # Rebuild estimator from the best parameter values.
        best_estimator = self.build_model(
            optuna.trial.FixedTrial(best_trial.params),
            model_name
        )

        self.studies[model_name] = study
        self.best_estimators[model_name] = best_estimator

        self.comparison[model_name] = {
            "best_cv_score": float(study.best_value),
            "best_parameters": study.best_params
        }

        print(f"\nBest score for {model_name}: {study.best_value}")
        print("Best parameters:", study.best_params)

    def run(self):

        if self.output_dir is not None:
            model_dir = os.path.join(self.output_dir, "models")
            report_dir = os.path.join(self.output_dir, "reports")
        else:
            model_dir = "models"
            report_dir = "reports"

        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(report_dir, exist_ok=True)

        if self.problem_type == "classification":

            cv = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=42
            )

        else:

            cv = KFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=42
            )

        model_names = (
            self.model_names
            if self.model_names is not None
            else self.get_model_names()
        )

        print("\nStarting multi-model hyperparameter optimization")
        print("Models:", len(model_names))
        print("Trials per model:", self.n_trials)
        print("Total trials:", len(model_names) * self.n_trials)

        for model_name in model_names:

            print("\n" + "=" * 55)
            print("Optimizing:", model_name)
            print("=" * 55)

            try:
                self.optimize_model(model_name, cv)

            except Exception as error:
                print(f"Optimization failed for {model_name}: {error}")

        if not self.comparison:
            raise RuntimeError("All model optimizations failed.")

        # Select the best tuned model using CV score only.
        if self.optimization_metric in ["rmse", "mae"]:

            self.best_model_name = min(
                self.comparison,
                key=lambda name: self.comparison[name]["best_cv_score"]
            )

        else:

            self.best_model_name = max(
                self.comparison,
                key=lambda name: self.comparison[name]["best_cv_score"]
            )
        best_estimator = self.best_estimators[self.best_model_name]

        self.best_model = self.build_pipeline(best_estimator)

        # Fit selected pipeline on complete training data.
        self.best_model.fit(
            self.X_train,
            self.y_train
        )

        # Final evaluation on untouched test data.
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

            test_metrics = {
                "r2": float(
                    r2_score(self.y_test, predictions)
                ),
                "mae": float(
                    mean_absolute_error(self.y_test, predictions)
                ),
                "rmse": float(
                    np.sqrt(
                        mean_squared_error(self.y_test, predictions)
                    )
                )
            }

        model_path = os.path.join(
            model_dir,
            "best_model.joblib"
        )

        joblib.dump(self.best_model, model_path)

        # Store the complete history of every Optuna trial.
        trial_history = {
            model_name: [
                {
                    "trial_number": trial.number,
                    "score": (
                        float(trial.value)
                        if trial.value is not None
                        else None
                    ),
                    "params": trial.params,
                    "state": trial.state.name
                }
                for trial in study.trials
            ]
            for model_name, study in self.studies.items()
        }

        report = {
            "problem_type": self.problem_type,
            "best_model": self.best_model_name,
            "optimization_metric": self.optimization_metric,
            "model_comparison": self.comparison,
            "trial_history": trial_history,
            "test_metrics": test_metrics,
            "cv_folds": self.cv_folds,
            "trials_per_model": self.n_trials,
            "total_successful_models": len(self.comparison)
        }

        report_path = os.path.join(
            report_dir,
            "optimization_report.json"
        )

        with open(report_path, "w") as file:
            json.dump(report, file, indent=4)

        print("\n" + "=" * 55)
        print("MULTI-MODEL OPTIMIZATION COMPLETED")
        print("=" * 55)

        print("\nBest tuned model:", self.best_model_name)
        print("Final test metrics:", test_metrics)
        print(f"\nSaved model: {model_path}")
        print(f"Saved report: {report_path}")

        return report
