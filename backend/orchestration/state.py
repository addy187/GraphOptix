
from typing import TypedDict, Any


class AutoMLState(TypedDict, total=False):

    # User input
    file_path: str
    target_column: str
    user_objective: str
    run_id: str

    # Dataset processing
    data: Any
    dataset_report: dict
    cleaning_report: dict
    eda_report: dict

    # Feature engineering
    feature_agent: Any
    problem_type: str
    feature_engineering_report: dict
    feature_engineering_artifacts: dict
    # Agent 2: ML strategy
    strategy: dict
    strategy_reasoning: list

    # Model optimization
    optimizer_report: dict
    model: Any
    current_round: int
    max_rounds: int

    # Agent 2: Result review
    review_report: dict
    review_decision: str

    # Experiment management
    experiment_dir: str
    experiment_history: list
    best_experiment: dict

    # Model evaluation
    evaluation_report: dict

    # SHAP explainability
    shap_report: dict

    # Agent 1: Final response
    final_response: str

    # Workflow status
    status: str
    error: str
    run_dir: str
    reports_dir: str
    models_dir: str
    best_model_path: str
    model_path: str
    shap_background_path: str
    summary_path: str