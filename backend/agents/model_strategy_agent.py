import json
from backend.llm.gemini_client import GeminiClient


class MLStrategyAgent:

    def __init__(self):

        self.llm = GeminiClient()

        self.classification_models = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Hist Gradient Boosting",
            "KNN"
        ]

        self.regression_models = [
            "Ridge Regression",
            "Decision Tree",
            "Random Forest",
            "Extra Trees",
            "Hist Gradient Boosting",
            "KNN"
        ]

    def generate_strategy(self, project_context, user_objective=None):

        prompt = f"""
You are an expert Machine Learning Strategy Agent.

Your task is to analyse an ML project and recommend
an effective model optimisation strategy.

PROJECT INFORMATION:

{json.dumps(project_context, indent=2, default=str)}

USER OBJECTIVE:

{user_objective or "Choose a suitable model with good generalisation."}

SUPPORTED CLASSIFICATION MODELS:

{self.classification_models}

SUPPORTED REGRESSION MODELS:

{self.regression_models}

INSTRUCTIONS:

1. Identify the problem type.
2. Select suitable models from the supported list only.
3. Consider dataset size, feature types and class imbalance.
4. Recommend an appropriate optimisation metric.
5. Explain why the selected models are suitable.
6. Suggest a reasonable number of Optuna trials per model.
7. Identify possible overfitting and data leakage risks.
8. Never promise a particular accuracy.
9. Do not invent dataset statistics.

Return ONLY valid JSON in this structure:

{{
    "problem_type": "classification or regression",
    "selected_models": [],
    "optimization_metric": "f1_macro or rmse",
    "trials_per_model": 20,
    "reasoning": [],
    "risks": [],
    "expected_evaluation": "Explain how results should be evaluated"
}}
"""

        response = self.llm.generate_response(prompt)

        try:

            # Remove optional Markdown code fences
            cleaned_response = response.strip()

            if cleaned_response.startswith("```"):
                cleaned_response = cleaned_response.split("\n", 1)[1]
                cleaned_response = cleaned_response.rsplit("```", 1)[0]

            strategy = json.loads(cleaned_response)

        except (json.JSONDecodeError, IndexError) as error:

            raise ValueError(
                "Gemini returned an invalid optimisation strategy."
            ) from error

        # Validate problem type
        problem_type = strategy.get("problem_type")

        if problem_type == "classification":
            allowed_models = self.classification_models

        elif problem_type == "regression":
            allowed_models = self.regression_models

        else:
            raise ValueError("Invalid problem type recommended by Gemini.")

        # Validate selected algorithms
        selected_models = strategy.get("selected_models", [])

        if not selected_models:
            raise ValueError("Gemini did not recommend any models.")

        invalid_models = [
            model for model in selected_models
            if model not in allowed_models
        ]

        if invalid_models:
            raise ValueError(
                f"Unsupported models recommended: {invalid_models}"
            )

        # Validate metric
        allowed_metrics = (
            ["f1_macro", "accuracy", "roc_auc"]
            if problem_type == "classification"
            else ["rmse", "mae", "r2"]
        )

        if strategy.get("optimization_metric") not in allowed_metrics:
            raise ValueError("Invalid optimization metric.")

        # Restrict trial budget
        trials = strategy.get("trials_per_model", 20)

        if not isinstance(trials, int) or isinstance(trials, bool):
            raise ValueError("Invalid trial budget.")

        strategy["trials_per_model"] = max(1, min(trials, 5))

        return strategy

    
    def review_results(self, optimization_report, experiment_history=None):

        # Only cross-validation results are used for tuning decisions.
        review_data = {
            "problem_type": optimization_report["problem_type"],
            "optimization_metric": optimization_report["optimization_metric"],
            "model_comparison": optimization_report["model_comparison"],
            "trial_history": optimization_report["trial_history"]
        }

        # Include only comparable previous rounds.
        previous_rounds = []

        if experiment_history:
            for item in experiment_history:
                if (
                    item.get("problem_type") == optimization_report["problem_type"]
                    and item.get("optimization_metric")
                    == optimization_report["optimization_metric"]
                ):
                    previous_rounds.append({
                        "round": item.get("round"),
                        "best_model": item.get("best_model"),
                        "cv_score": item.get("cv_score"),
                        "promoted": item.get("promoted")
                    })

        review_context = {
            "current_round_results": review_data,
            "previous_round_history": previous_rounds
        }

        prompt = f"""
    You are an expert ML Experiment Review Agent.

    Review the current Optuna experiment and compare it with previous
    optimization rounds.

    EXPERIMENT HISTORY AND CURRENT RESULTS:

    {json.dumps(review_context, indent=2, default=str)}

    Your responsibilities:

    1. Identify the best-performing model using cross-validation.
    2. Compare the current round against previous rounds.
    3. Check whether the current round improved the best CV score.
    4. Identify models and search areas already explored.
    5. Avoid repeating unsuccessful experiments without justification.
    6. Decide whether another optimization round is justified.
    7. Recommend only supported models.
    8. Do not promise improved performance.
    9. Stop if there is insufficient evidence of useful predictive signal.
    10. Never use held-out test metrics to guide optimization.

    For RMSE and MAE, lower scores are better.
    For all other supported metrics, higher scores are better.

    Supported classification models:
    {self.classification_models}

    Supported regression models:
    {self.regression_models}

    Return ONLY valid JSON:

    {{
        "decision": "run_another_round or stop",
        "selected_models": [],
        "trials_per_model": 10,
        "reasoning": [],
        "areas_to_explore": [],
        "stopping_reason": ""
    }}
    """

        response = self.llm.generate_response(prompt)

        try:
            cleaned = response.strip()

            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                cleaned = cleaned.rsplit("```", 1)[0]

            review = json.loads(cleaned)

        except (json.JSONDecodeError, IndexError) as error:
            raise ValueError(
                "Agent 2 returned an invalid review."
            ) from error

        if review.get("decision") not in [
            "run_another_round",
            "stop"
        ]:
            raise ValueError("Invalid review decision.")

        allowed_models = (
            self.classification_models
            if optimization_report["problem_type"] == "classification"
            else self.regression_models
        )

        selected = review.get("selected_models", [])

        if any(model not in allowed_models for model in selected):
            raise ValueError("Agent 2 recommended an unsupported model.")

        if review["decision"] == "run_another_round" and not selected:
            raise ValueError("No models selected for the next round.")

        trials = review.get("trials_per_model", 10)

        if not isinstance(trials, int) or isinstance(trials, bool):
            raise ValueError("Invalid trial budget.")

        review["trials_per_model"] = max(1, min(trials, 5))

        return review
