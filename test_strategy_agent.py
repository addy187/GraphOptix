import json

from pathlib import Path
from backend.agents.model_strategy_agent import MLStrategyAgent


project_root = Path(__file__).resolve().parent

report_path = (
    project_root
    / "reports"
    / "workflow_summary.json"
)

with open(report_path, "r") as file:
    project_context = json.load(file)


agent = MLStrategyAgent()

strategy = agent.generate_strategy(
    project_context=project_context,
    user_objective=(
        "Select the most suitable classification model "
        "and improve generalisation."
    )
)

print("\n===== ML STRATEGY FROM AGENT 2 =====\n")

print(json.dumps(strategy, indent=4))