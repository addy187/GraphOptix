import json
from pathlib import Path

from backend.agents.model_strategy_agent import MLStrategyAgent


ROOT = Path(__file__).resolve().parent

report_path = ROOT / "reports" / "optimization_report.json"

with open(report_path, "r") as file:
    optimization_report = json.load(file)


agent = MLStrategyAgent()

review = agent.review_results(optimization_report)

print("\n===== AGENT 2 EXPERIMENT REVIEW =====")

print(json.dumps(review, indent=4))

print("\n===== REVIEW SUMMARY =====")

print("Decision:", review["decision"])
print("Selected models:", review["selected_models"])
print("Trials per model:", review["trials_per_model"])
print("Reasoning:", review["reasoning"])