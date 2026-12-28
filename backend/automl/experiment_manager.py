
import os
import json
import shutil


class ExperimentManager:

    def __init__(self, project_dir="."):
        self.project_dir = project_dir

        self.experiments_dir = os.path.join(
            project_dir, "experiments"
        )

        os.makedirs(self.experiments_dir, exist_ok=True)

        self.history_path = None
        self.run_dir = None
        self.final_model_path = None

    def load_history(self):
        if (
            not self.history_path
            or not os.path.exists(self.history_path)
        ):
            return []

        with open(self.history_path, "r") as file:
            return json.load(file)

    def compare_round(self, round_dir):

        round_dir = os.path.abspath(round_dir)
        self.run_dir = os.path.dirname(round_dir)

        # Every run has its own experiment history.
        self.history_path = os.path.join(
            self.run_dir,
            "experiment_history.json"
        )

        # Every run has its own promoted model.
        final_models_dir = os.path.join(
            self.run_dir,
            "final",
            "models"
        )

        os.makedirs(final_models_dir, exist_ok=True)

        self.final_model_path = os.path.join(
            final_models_dir,
            "best_model.joblib"
        )

        report_path = os.path.join(
            round_dir,
            "reports",
            "optimization_report.json"
        )

        model_path = os.path.join(
            round_dir,
            "models",
            "best_model.joblib"
        )

        if not os.path.exists(report_path):
            raise FileNotFoundError(report_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)

        with open(report_path, "r") as file:
            report = json.load(file)

        metric = report["optimization_metric"]

        score = report["model_comparison"][
            report["best_model"]
        ]["best_cv_score"]

        history = self.load_history()

        round_name = os.path.basename(
            os.path.normpath(round_dir)
        )

        # Prevent duplicate history entries.
        for item in history:
            if item["round"] == round_name:
                print(
                    f"Round {round_name} already exists in history."
                )
                return item

        comparable = [
            item for item in history
            if item["optimization_metric"] == metric
            and item["problem_type"] == report["problem_type"]
        ]

        if comparable:
            if metric in ["rmse", "mae"]:
                previous_best = min(
                    comparable,
                    key=lambda x: x["cv_score"]
                )
            else:
                previous_best = max(
                    comparable,
                    key=lambda x: x["cv_score"]
                )
        else:
            previous_best = None

        if previous_best is None:
            is_better = True
        elif metric in ["rmse", "mae"]:
            is_better = score < previous_best["cv_score"]
        else:
            is_better = score > previous_best["cv_score"]

        if is_better:
            shutil.copy2(
                model_path,
                self.final_model_path
            )

        entry = {
            "round": round_name,
            "best_model": report["best_model"],
            "optimization_metric": metric,
            "cv_score": score,
            "problem_type": report["problem_type"],
            "promoted": is_better,
            "model_path": self.final_model_path
        }

        history.append(entry)

        with open(self.history_path, "w") as file:
            json.dump(history, file, indent=4)

        print("Run-specific model path:", self.final_model_path)

        return entry
