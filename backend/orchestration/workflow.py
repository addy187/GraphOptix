
import json
import os
import uuid
import time
from pathlib import Path

import joblib

from langgraph.graph import StateGraph, START, END

from backend.orchestration.state import AutoMLState

from backend.data_engine.dataset_intelligence import DatasetIntelligence
from backend.data_engine.data_cleaner import DataCleaningAgent

from backend.agents.eda_agent import EDAAgent
from backend.agents.feature_engineering_agent import FeatureEngineeringAgent
from backend.agents.model_evaluation_agent import ModelEvaluationAgent
from backend.agents.shap_explainability_agent import SHAPExplainabilityAgent
from backend.agents.model_strategy_agent import MLStrategyAgent

from backend.automl.hyperparameter_optimizer import HyperparameterOptimizer
from backend.automl.experiment_manager import ExperimentManager


class AutoMLWorkflow:

    def __init__(
        self,
        test_size=0.2,
        random_state=42,
        cv_folds=5,
        n_trials=20,
        max_rounds=3,
        progress_callback=None
    ):

        self.project_root = Path(__file__).resolve().parents[2]

        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.n_trials = n_trials
        self.max_rounds = max_rounds

        # Callback supplied by FastAPI for progress updates.
        self.progress_callback = progress_callback

        self.strategy_agent = MLStrategyAgent()

        self.experiment_manager = ExperimentManager(
            project_dir=str(self.project_root)
        )

        self.shap_agent = None

        self.graph = self.build_graph()

    # -------------------------------------------------
    # PROGRESS TRACKING
    # -------------------------------------------------

    def tracked_node(self, stage_name, node_function):

        def execute(state):

            started_at = time.time()

            current_round = state.get("current_round", 1)

            if self.progress_callback:

                self.progress_callback(
                    stage_name,
                    "running",
                    {
                        "round": current_round,
                        "started_at": started_at
                    }
                )

            try:

                result = node_function(state)

                duration = round(
                    time.time() - started_at,
                    2
                )

                if self.progress_callback:

                    self.progress_callback(
                        stage_name,
                        "completed",
                        {
                            "round": current_round,
                            "duration_seconds": duration,
                            "completed_at": time.time()
                        }
                    )

                return result

            except Exception as exc:

                duration = round(
                    time.time() - started_at,
                    2
                )

                if self.progress_callback:

                    self.progress_callback(
                        stage_name,
                        "failed",
                        {
                            "round": current_round,
                            "duration_seconds": duration,
                            "error": str(exc),
                            "completed_at": time.time()
                        }
                    )

                raise

        return execute

    # -------------------------------------------------
    # PATH HELPERS
    # -------------------------------------------------

    def get_run_dir(self, state):

        return (
            self.project_root
            / "experiments"
            / state["run_id"]
        )

    def get_reports_dir(self, state):

        path = self.get_run_dir(state) / "final" / "reports"

        path.mkdir(parents=True, exist_ok=True)

        return path

    def get_processed_dir(self, state):

        path = self.get_run_dir(state) / "final" / "processed"

        path.mkdir(parents=True, exist_ok=True)

        return path

    # -------------------------------------------------
    # NODE 1: DATASET INTELLIGENCE
    # -------------------------------------------------

    def dataset_intelligence_node(self, state):

        print("\n========== DATASET INTELLIGENCE ==========")

        intelligence = DatasetIntelligence(
            file_path=state["file_path"],
            target_column=state["target_column"]
        )

        data = intelligence.load_data()

        dataset_report = intelligence.generate_report()

        report_path = (
            self.get_reports_dir(state) / "dataset_report.json"
        )

        intelligence.save_report(str(report_path))

        return {
            "data": data,
            "dataset_report": dataset_report
        }

    # -------------------------------------------------
    # NODE 2: DATA CLEANING
    # -------------------------------------------------

    def data_cleaning_node(self, state):

        print("\n========== DATA CLEANING ==========")

        cleaner = DataCleaningAgent(
            data=state["data"],
            target_column=state["target_column"]
        )

        cleaned_data, cleaning_report = cleaner.clean()

        cleaned_path = (
            self.get_processed_dir(state) / "cleaned_dataset.csv"
        )

        report_path = (
            self.get_reports_dir(state) / "cleaning_report.json"
        )

        cleaner.save_results(
            output_path=str(cleaned_path),
            report_path=str(report_path)
        )

        return {
            "data": cleaned_data,
            "cleaning_report": cleaning_report
        }

    # -------------------------------------------------
    # NODE 3: EXPLORATORY DATA ANALYSIS
    # -------------------------------------------------

    def eda_node(self, state):

        print("\n========== EXPLORATORY DATA ANALYSIS ==========")

        eda_agent = EDAAgent(
            data=state["data"],
            target_column=state["target_column"]
        )

        eda_report = eda_agent.run_analysis()

        report_path = (
            self.get_reports_dir(state) / "eda_report.json"
        )

        with open(report_path, "w") as file:

            json.dump(
                eda_report,
                file,
                indent=4,
                default=str
            )

        return {
            "eda_report": eda_report
        }

    # -------------------------------------------------
    # NODE 4: FEATURE ENGINEERING
    # -------------------------------------------------

    def feature_engineering_node(self, state):

        print("\n========== FEATURE ENGINEERING ==========")

        feature_agent = FeatureEngineeringAgent(
            test_size=self.test_size,
            random_state=self.random_state
        )

        feature_agent.run(
            df=state["data"],
            target_column=state["target_column"]
        )

        processed_dir = self.get_processed_dir(state)
        reports_dir = self.get_reports_dir(state)

        # Persist split data so a human can inspect the exact rows
        # used by the model pipeline. Preprocessing is still fitted
        # inside the model pipeline, so these are pre-transform splits.
        feature_agent.X_train.to_csv(processed_dir / "X_train.csv", index=False)
        feature_agent.X_test.to_csv(processed_dir / "X_test.csv", index=False)
        feature_agent.y_train.to_frame(name=state["target_column"]).to_csv(
            processed_dir / "y_train.csv", index=False
        )
        feature_agent.y_test.to_frame(name=state["target_column"]).to_csv(
            processed_dir / "y_test.csv", index=False
        )

        joblib.dump(
            feature_agent.preprocessor,
            processed_dir / "preprocessor_config.joblib"
        )

        feature_report = dict(feature_agent.report or {})
        feature_report["preprocessing_details"] = {
            "numeric": "Median imputation followed by StandardScaler",
            "categorical": "Most-frequent imputation followed by OneHotEncoder(handle_unknown='ignore')",
            "fitting_status": "Preprocessor configuration saved; fitting occurs inside the model pipeline.",
            "note": "X_train/X_test and y_train/y_test are pre-transform split data."
        }
        feature_report["artifacts"] = {
            "X_train": "processed/X_train.csv",
            "X_test": "processed/X_test.csv",
            "y_train": "processed/y_train.csv",
            "y_test": "processed/y_test.csv",
            "preprocessor_config": "processed/preprocessor_config.joblib"
        }

        with open(reports_dir / "feature_engineering_report.json", "w") as file:
            json.dump(feature_report, file, indent=4, default=str)

        return {
            "feature_agent": feature_agent,
            "problem_type": feature_agent.problem_type
        }

    # -------------------------------------------------
    # NODE 5: AGENT 2 - ML STRATEGY GENERATION
    # -------------------------------------------------

    def strategy_generation_node(self, state):

        print("\n========== AGENT 2: ML STRATEGY ==========")

        project_context = {
            "dataset_report": state.get("dataset_report", {}),
            "cleaning_report": state.get("cleaning_report", {}),
            "eda_report": state.get("eda_report", {}),
            "problem_type": state["problem_type"],
            "target_column": state["target_column"]
        }

        strategy = self.strategy_agent.generate_strategy(
            project_context=project_context,
            user_objective=state.get("user_objective")
        )

        if strategy["problem_type"] != state["problem_type"]:

            raise ValueError(
                "Agent 2 recommended a different problem type "
                "than the detected dataset problem type."
            )

        print("Selected models:", strategy["selected_models"])

        print(
            "Optimization metric:",
            strategy["optimization_metric"]
        )

        print(
            "Trials per model:",
            strategy["trials_per_model"]
        )

        return {
            "strategy": strategy,
            "strategy_reasoning": strategy.get("reasoning", [])
        }

    # -------------------------------------------------
    # NODE 6: HYPERPARAMETER OPTIMIZATION
    # -------------------------------------------------

    def optimization_node(self, state):

        print("\n========== AGENT-GUIDED OPTIMIZATION ==========")

        feature_agent = state["feature_agent"]

        strategy = state["strategy"]

        current_round = state.get("current_round", 1)

        experiment_dir = (
            self.get_run_dir(state)
            / f"round_{current_round:03d}"
        )

        experiment_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        optimizer = HyperparameterOptimizer(
            X_train=feature_agent.X_train,
            X_test=feature_agent.X_test,
            y_train=feature_agent.y_train,
            y_test=feature_agent.y_test,
            preprocessor=feature_agent.preprocessor,
            problem_type=feature_agent.problem_type,
            cv_folds=self.cv_folds,
            n_trials=strategy["trials_per_model"],
            model_names=strategy["selected_models"],
            optimization_metric=strategy["optimization_metric"],
            output_dir=str(experiment_dir)
        )

        optimizer_report = optimizer.run()

        print("Optimization round:", current_round)

        print(
            "Best model:",
            optimizer_report["best_model"]
        )

        return {
            "model": optimizer.best_model,
            "optimizer_report": optimizer_report,
            "experiment_dir": str(experiment_dir)
        }

    # -------------------------------------------------
    # NODE 7: EXPERIMENT MANAGEMENT
    # -------------------------------------------------

    def experiment_management_node(self, state):

        print("\n========== EXPERIMENT MANAGEMENT ==========")

        current_result = self.experiment_manager.compare_round(
            state["experiment_dir"]
        )

        history = self.experiment_manager.load_history()

        if not history:

            raise ValueError(
                "Experiment history is empty."
            )

        metric = current_result["optimization_metric"]

        comparable = [
            item
            for item in history
            if item["optimization_metric"] == metric
            and item["problem_type"] == current_result["problem_type"]
        ]

        if not comparable:

            raise ValueError(
                "No comparable experiments found."
            )

        if metric in ["rmse", "mae"]:

            best_experiment = min(
                comparable,
                key=lambda item: item["cv_score"]
            )

        else:

            best_experiment = max(
                comparable,
                key=lambda item: item["cv_score"]
            )

        best_model_path = Path(
            self.experiment_manager.final_model_path
        )

        if not best_model_path.exists():

            raise FileNotFoundError(
                f"Promoted model not found: {best_model_path}"
            )

        best_model = joblib.load(best_model_path)

        print("Current round:", current_result["round"])

        print(
            "Current candidate:",
            current_result["best_model"]
        )

        print(
            "Current CV score:",
            current_result["cv_score"]
        )

        print(
            "Current candidate promoted:",
            current_result["promoted"]
        )

        print("\nOverall best experiment:")

        print("Round:", best_experiment["round"])

        print("Model:", best_experiment["best_model"])

        print("CV score:", best_experiment["cv_score"])

        return {
            "best_experiment": best_experiment,
            "experiment_history": history,
            "model": best_model,
            "best_model_path": str(best_model_path)
        }

    # -------------------------------------------------
    # NODE 8: AGENT 2 - EXPERIMENT REVIEW
    # -------------------------------------------------

    def review_node(self, state):

        print("\n========== AGENT 2: EXPERIMENT REVIEW ==========")

        review = self.strategy_agent.review_results(
            optimization_report=state["optimizer_report"],
            experiment_history=state.get("experiment_history", [])
        )

        current_round = state.get("current_round", 1)

        if current_round >= self.max_rounds:

            review["decision"] = "stop"

            review["stopping_reason"] = (
                f"Maximum optimization rounds "
                f"({self.max_rounds}) reached."
            )

        print("Review decision:", review["decision"])

        print(
            "Reasoning:",
            review.get("reasoning", [])
        )

        return {
            "review_report": review,
            "review_decision": review["decision"]
        }

    # -------------------------------------------------
    # NODE 9: PREPARE NEXT OPTIMIZATION ROUND
    # -------------------------------------------------

    def prepare_next_round_node(self, state):

        print("\n========== PREPARING NEXT ROUND ==========")

        review = state["review_report"]

        next_round = state.get("current_round", 1) + 1

        next_strategy = {
            "problem_type": state["problem_type"],
            "selected_models": review["selected_models"],
            "optimization_metric": state["strategy"][
                "optimization_metric"
            ],
            "trials_per_model": review["trials_per_model"],
            "reasoning": review.get("reasoning", []),
            "risks": state["strategy"].get("risks", [])
        }

        print("Next round:", next_round)

        print(
            "Models:",
            next_strategy["selected_models"]
        )

        print(
            "Trials per model:",
            next_strategy["trials_per_model"]
        )

        return {
            "current_round": next_round,
            "strategy": next_strategy
        }

    # -------------------------------------------------
    # NODE 10: MODEL EVALUATION
    # -------------------------------------------------

    def model_evaluation_node(self, state):

        print("\n========== MODEL EVALUATION ==========")

        feature_agent = state["feature_agent"]

        evaluator = ModelEvaluationAgent(
            model=state["model"],
            X_test=feature_agent.X_test,
            y_test=feature_agent.y_test,
            problem_type=state["problem_type"]
        )

        evaluation_report = evaluator.run()

        report_path = (
            self.get_reports_dir(state) / "evaluation_report.json"
        )

        with open(report_path, "w") as file:

            json.dump(
                evaluation_report,
                file,
                indent=4,
                default=str
            )

        return {
            "evaluation_report": evaluation_report
        }

    # -------------------------------------------------
    # NODE 11: SHAP EXPLAINABILITY
    # -------------------------------------------------

    def shap_explainability_node(self, state):

        print("\n========== SHAP EXPLAINABILITY ==========")

        feature_agent = state["feature_agent"]

        model = state.get("model")

        if model is None:

            raise ValueError(
                "Cannot run SHAP explainability: trained model not found."
            )

        shap_agent = SHAPExplainabilityAgent(
            model=model,
            X_test=feature_agent.X_test,
            problem_type=state["problem_type"],
            max_samples=100
        )

        shap_report = shap_agent.run()

        self.shap_agent = shap_agent

        background_path = (
            self.get_reports_dir(state) / "shap_background.csv"
        )

        feature_agent.X_test.to_csv(
            background_path,
            index=False
        )

        shap_report_path = (
            self.get_reports_dir(state) / "shap_report.json"
        )

        with open(shap_report_path, "w") as file:

            json.dump(
                shap_report,
                file,
                indent=4,
                default=str
            )

        print(
            "SHAP background saved:",
            str(background_path)
        )

        print(
            "SHAP explainability completed successfully."
        )

        return {
            "shap_report": shap_report,
            "shap_background_path": str(background_path)
        }

    # -------------------------------------------------
    # CONDITIONAL ROUTING
    # -------------------------------------------------

    def route_after_review(self, state):

        decision = state.get("review_decision", "stop")

        current_round = state.get("current_round", 1)

        if (
            decision == "run_another_round"
            and current_round < self.max_rounds
        ):

            print(
                "\nLangGraph decision: CONTINUE OPTIMIZATION"
            )

            return "continue"

        print(
            "\nLangGraph decision: STOP OPTIMIZATION"
        )

        return "stop"

    # -------------------------------------------------
    # BUILD LANGGRAPH
    # -------------------------------------------------

    def build_graph(self):

        workflow = StateGraph(AutoMLState)

        # Every node is wrapped with real progress tracking.

        workflow.add_node(
            "dataset_intelligence",
            self.tracked_node(
                "dataset_intelligence",
                self.dataset_intelligence_node
            )
        )

        workflow.add_node(
            "data_cleaning",
            self.tracked_node(
                "data_cleaning",
                self.data_cleaning_node
            )
        )

        workflow.add_node(
            "eda",
            self.tracked_node(
                "eda",
                self.eda_node
            )
        )

        workflow.add_node(
            "feature_engineering",
            self.tracked_node(
                "feature_engineering",
                self.feature_engineering_node
            )
        )

        workflow.add_node(
            "strategy_generation",
            self.tracked_node(
                "strategy_generation",
                self.strategy_generation_node
            )
        )

        workflow.add_node(
            "optimization",
            self.tracked_node(
                "optimization",
                self.optimization_node
            )
        )

        workflow.add_node(
            "experiment_management",
            self.tracked_node(
                "experiment_management",
                self.experiment_management_node
            )
        )

        workflow.add_node(
            "review",
            self.tracked_node(
                "review",
                self.review_node
            )
        )

        workflow.add_node(
            "prepare_next_round",
            self.tracked_node(
                "prepare_next_round",
                self.prepare_next_round_node
            )
        )

        workflow.add_node(
            "model_evaluation",
            self.tracked_node(
                "model_evaluation",
                self.model_evaluation_node
            )
        )

        workflow.add_node(
            "shap_explainability",
            self.tracked_node(
                "shap_explainability",
                self.shap_explainability_node
            )
        )

        # Graph edges remain unchanged.

        workflow.add_edge(
            START,
            "dataset_intelligence"
        )

        workflow.add_edge(
            "dataset_intelligence",
            "data_cleaning"
        )

        workflow.add_edge(
            "data_cleaning",
            "eda"
        )

        workflow.add_edge(
            "eda",
            "feature_engineering"
        )

        workflow.add_edge(
            "feature_engineering",
            "strategy_generation"
        )

        workflow.add_edge(
            "strategy_generation",
            "optimization"
        )

        workflow.add_edge(
            "optimization",
            "experiment_management"
        )

        workflow.add_edge(
            "experiment_management",
            "review"
        )

        workflow.add_conditional_edges(
            "review",
            self.route_after_review,
            {
                "continue": "prepare_next_round",
                "stop": "model_evaluation"
            }
        )

        workflow.add_edge(
            "prepare_next_round",
            "optimization"
        )

        workflow.add_edge(
            "model_evaluation",
            "shap_explainability"
        )

        workflow.add_edge(
            "shap_explainability",
            END
        )

        return workflow.compile()

    # -------------------------------------------------
    # RUN COMPLETE WORKFLOW
    # -------------------------------------------------

    def run(
        self,
        file_path,
        target_column,
        user_objective=None,
        run_id=None
    ):

        print("\n" + "=" * 60)

        print("AUTODATASCIENTIST WORKFLOW STARTED")

        print("=" * 60)

        self.shap_agent = None

        # Accept a run ID generated by FastAPI.
        # Generate one only when the caller does not supply it.

        run_id = run_id or uuid.uuid4().hex[:8]

        run_dir = (
            self.project_root
            / "experiments"
            / run_id
        )

        reports_dir = (
            run_dir
            / "final"
            / "reports"
        )

        models_dir = (
            run_dir
            / "final"
            / "models"
        )

        processed_dir = (
            run_dir
            / "final"
            / "processed"
        )

        reports_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        models_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        processed_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        initial_state = {
            "file_path": str(Path(file_path).resolve()),
            "target_column": target_column,
            "user_objective": user_objective,
            "current_round": 1,
            "max_rounds": self.max_rounds,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "reports_dir": str(reports_dir),
            "models_dir": str(models_dir),
            "experiment_history": [],
            "status": "running"
        }

        final_state = self.graph.invoke(initial_state)

        final_state["status"] = "completed"

        # -------------------------------------------------
        # VERIFY PROMOTED MODEL
        # -------------------------------------------------

        promoted_model_path = Path(
            final_state["best_model_path"]
        )

        if not promoted_model_path.exists():

            raise FileNotFoundError(
                "Final promoted model is missing: "
                f"{promoted_model_path}"
            )

        # -------------------------------------------------
        # COPY FINAL MODEL
        # -------------------------------------------------

        final_model_path = (
            models_dir
            / "best_model.joblib"
        )

        if (
            promoted_model_path.resolve()
            != final_model_path.resolve()
        ):

            import shutil

            shutil.copy2(
                promoted_model_path,
                final_model_path
            )

        # -------------------------------------------------
        # SHAP BACKGROUND PATH
        # -------------------------------------------------

        shap_background_path = Path(
            final_state["shap_background_path"]
        )

        try:

            relative_shap_path = str(
                shap_background_path.relative_to(
                    self.project_root
                )
            )

        except ValueError:

            relative_shap_path = str(
                shap_background_path
            )

        # -------------------------------------------------
        # CONSOLIDATED RUN-SPECIFIC SUMMARY
        # -------------------------------------------------

        summary = {

            "status": "completed",

            "run_id": run_id,

            "file_path": str(file_path),

            "target_column": target_column,

            "problem_type": final_state["problem_type"],

            "dataset_report": final_state.get(
                "dataset_report",
                {}
            ),

            "cleaning_report": final_state.get(
                "cleaning_report",
                {}
            ),

            "eda_report": final_state.get(
                "eda_report",
                {}
            ),

            "strategy": final_state.get(
                "strategy",
                {}
            ),

            "strategy_reasoning": final_state.get(
                "strategy_reasoning",
                []
            ),

            "experiment_history": final_state.get(
                "experiment_history",
                []
            ),

            "best_experiment": final_state.get(
                "best_experiment",
                {}
            ),

            "review_report": final_state.get(
                "review_report",
                {}
            ),

            "optimizer_report": final_state.get(
                "optimizer_report",
                {}
            ),

            "evaluation_report": final_state.get(
                "evaluation_report",
                {}
            ),

            "shap_report": final_state.get(
                "shap_report",
                {}
            ),

            "model_path": str(
                final_model_path.relative_to(
                    self.project_root
                )
            ),

            "shap_background_path": relative_shap_path,

            "shap_available": shap_background_path.exists(),

            "summary_path": str(
                (
                    reports_dir
                    / "workflow_summary.json"
                ).relative_to(
                    self.project_root
                )
            )
        }

        summary_path = (
            reports_dir
            / "workflow_summary.json"
        )

        with open(summary_path, "w") as file:

            json.dump(
                summary,
                file,
                indent=4,
                default=str
            )

        final_state["summary_path"] = str(
            summary_path
        )

        final_state["model_path"] = str(
            final_model_path
        )

        print("\n" + "=" * 60)

        print("AUTODATASCIENTIST WORKFLOW COMPLETED")

        print("=" * 60)

        print("Run ID:", run_id)

        print(
            "Problem type:",
            final_state["problem_type"]
        )

        print(
            "Best model:",
            final_state["best_experiment"]["best_model"]
        )

        print(
            "Evaluation metrics:",
            final_state["evaluation_report"].get(
                "metrics",
                {}
            )
        )

        print("Final model:", final_model_path)

        print("SHAP background:", shap_background_path)

        print("Workflow summary:", summary_path)

        return final_state
