
import json
import re
from pathlib import Path

import joblib
import pandas as pd

from google.genai import types

from backend.llm.gemini_client import GeminiClient
from backend.tools.prediction_tool import PredictionTool
from backend.tools.model_inspection_tool import ModelInspectionTool
from backend.agents.shap_explainability_agent import (
    SHAPExplainabilityAgent
)


class AutoDataScientistChatbot:

    def __init__(self, run_id):

        self.project_root = Path(__file__).resolve().parents[2]

        # -------------------------------------------------
        # VALIDATE WORKFLOW RUN ID
        # -------------------------------------------------

        if not isinstance(run_id, str) or not re.fullmatch(
            r"[a-fA-F0-9]{8}", run_id
        ):
            raise ValueError("Invalid workflow run ID.")

        self.run_id = run_id

        experiments_dir = (
            self.project_root / "experiments"
        ).resolve()

        self.run_dir = (
            experiments_dir / run_id
        ).resolve()

        if not self.run_dir.is_relative_to(experiments_dir):
            raise ValueError("Invalid experiment directory.")

        # -------------------------------------------------
        # RUN-SPECIFIC ARTIFACT PATHS
        # -------------------------------------------------

        self.reports_dir = (
            self.run_dir / "final" / "reports"
        )

        self.model_path = (
            self.run_dir
            / "final"
            / "models"
            / "best_model.joblib"
        )

        self.summary_path = (
            self.reports_dir / "workflow_summary.json"
        )

        if not self.summary_path.exists():
            raise FileNotFoundError(
                f"Workflow summary not found: {self.summary_path}"
            )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Run-specific model not found: {self.model_path}"
            )

        # -------------------------------------------------
        # LOAD VERIFIED WORKFLOW SUMMARY
        # -------------------------------------------------

        with open(self.summary_path, "r") as file:
            self.project_data = json.load(file)

        if self.project_data.get("run_id") != self.run_id:
            raise ValueError(
                "Workflow summary run ID does not match "
                "the requested experiment."
            )

        if self.project_data.get("status") != "completed":
            raise ValueError(
                "Chatbot can only access completed workflow runs."
            )

        # -------------------------------------------------
        # INITIALIZE AI AND MODEL TOOLS
        # -------------------------------------------------

        self.llm = GeminiClient()

        # Load only the model belonging to this workflow run.
        self.predictor = PredictionTool(
            model_path=self.model_path
        )

        self.inspector = ModelInspectionTool(
            model_path=str(self.model_path)
        )

        # -------------------------------------------------
        # CONVERSATION STATE
        # -------------------------------------------------

        self.conversation_history = []

        self.last_prediction = None

        self.shap_agent = None

        self.shap_background_path = (
            self._get_shap_background_path()
        )

    # -------------------------------------------------
    # SHAP BACKGROUND PATH
    # -------------------------------------------------

    def _get_shap_background_path(self):

        path_value = self.project_data.get(
            "shap_background_path"
        )

        if not path_value:
            return None

        path = Path(path_value)

        if not path.is_absolute():
            path = self.project_root / path

        return path.resolve()

    # -------------------------------------------------
    # MODEL METRICS
    # -------------------------------------------------

    def get_model_metrics(self):

        evaluation = self.project_data.get(
            "evaluation_report", {}
        )

        return {
            "run_id": self.run_id,

            "problem_type": self.project_data.get(
                "problem_type"
            ),

            "target_column": self.project_data.get(
                "target_column"
            ),

            "metrics": evaluation.get(
                "metrics", {}
            ),

            "best_experiment": self.project_data.get(
                "best_experiment", {}
            )
        }

    # -------------------------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------------------------

    def get_feature_importance(self):

        evaluation = self.project_data.get(
            "evaluation_report", {}
        )

        shap_report = self.project_data.get(
            "shap_report", {}
        )

        return {
            "permutation_importance": evaluation.get(
                "feature_importance", []
            ),

            "shap_importance": shap_report.get(
                "top_features", []
            ),

            "explainer": shap_report.get(
                "explainer"
            ),

            "model": shap_report.get(
                "model"
            )
        }

    # -------------------------------------------------
    # MODEL COMPARISON
    # -------------------------------------------------

    def compare_models(self):

        return {
            "optimization_metric": (
                self.project_data.get(
                    "strategy", {}
                ).get("optimization_metric")
            ),

            "experiment_history": self.project_data.get(
                "experiment_history", []
            )
        }

    # -------------------------------------------------
    # MODEL COEFFICIENTS
    # -------------------------------------------------

    def get_model_coefficients(self):

        try:

            return self.inspector.get_model_coefficients()

        except (
            AttributeError,
            TypeError,
            ValueError
        ) as error:

            return {
                "available": False,
                "message": str(error)
            }

    # -------------------------------------------------
    # GENERIC PREDICTION
    # -------------------------------------------------

    def predict(self, input_data):

        if isinstance(input_data, str):

            try:

                input_data = json.loads(input_data)

            except json.JSONDecodeError as error:

                raise ValueError(
                    "Input must be valid JSON."
                ) from error

        if not isinstance(input_data, dict):

            raise ValueError(
                "Prediction input must be a JSON object."
            )

        # Execute prediction using the current run's model.
        result = self.predictor.predict(input_data)

        self.last_prediction = {
            "run_id": self.run_id,
            "input": input_data,
            "result": result
        }

        return self.last_prediction

    # -------------------------------------------------
    # INITIALIZE SHAP EXPLAINER
    # -------------------------------------------------

    def initialize_shap_agent(self):

        if self.shap_agent is not None:
            return self.shap_agent

        if not self.shap_background_path:

            raise FileNotFoundError(
                "SHAP background path is not present "
                "in the run summary."
            )

        if not self.shap_background_path.exists():

            raise FileNotFoundError(
                "SHAP background not found: "
                f"{self.shap_background_path}"
            )

        model = joblib.load(
            self.model_path
        )

        background_data = pd.read_csv(
            self.shap_background_path
        )

        self.shap_agent = SHAPExplainabilityAgent(
            model=model,
            X_test=background_data,
            problem_type=self.project_data.get(
                "problem_type"
            ),
            max_samples=100
        )

        self.shap_agent.run()

        return self.shap_agent

    # -------------------------------------------------
    # INDIVIDUAL SHAP EXPLANATION
    # -------------------------------------------------

    def explain_prediction(self, input_data):

        if isinstance(input_data, str):

            try:

                input_data = json.loads(input_data)

            except json.JSONDecodeError as error:

                raise ValueError(
                    "Input must be valid JSON."
                ) from error

        if not isinstance(input_data, dict):

            raise ValueError(
                "Explanation input must be a JSON object."
            )

        shap_agent = self.initialize_shap_agent()

        explanation = shap_agent.explain_individual(
            input_data=input_data
        )

        return {
            "run_id": self.run_id,
            "input": input_data,
            "explanation": explanation
        }

    # -------------------------------------------------
    # GEMINI TOOL DECLARATIONS
    # -------------------------------------------------

    def get_tools(self):

        return [

            types.Tool(

                function_declarations=[

                    # 1MODEL METRICS

                    types.FunctionDeclaration(

                        name="get_model_metrics",

                        description=(
                            "Get verified evaluation metrics for "
                            "the currently selected workflow run."
                        ),

                        parameters={
                            "type": "OBJECT",
                            "properties": {}
                        }
                    ),

                    # 2. FEATURE IMPORTANCE

                    types.FunctionDeclaration(

                        name="get_feature_importance",

                        description=(
                            "Get actual permutation and SHAP "
                            "feature importance from the run."
                        ),

                        parameters={
                            "type": "OBJECT",
                            "properties": {}
                        }
                    ),

                    # 3. MODEL COMPARISON

                    types.FunctionDeclaration(

                        name="compare_models",

                        description=(
                            "Compare models evaluated during "
                            "the current workflow run."
                        ),

                        parameters={
                            "type": "OBJECT",
                            "properties": {}
                        }
                    ),

                    # 4. MODEL COEFFICIENTS

                    types.FunctionDeclaration(

                        name="get_model_coefficients",

                        description=(
                            "Get fitted model coefficients when "
                            "supported by the selected model."
                        ),

                        parameters={
                            "type": "OBJECT",
                            "properties": {}
                        }
                    ),

                    # 5. GENERIC PREDICTION

                    types.FunctionDeclaration(

                        name="predict",

                        description=(
                            "Make a real prediction using the saved "
                            "model. Pass input_data as a JSON string "
                            "containing every required feature and "
                            "its value. Use the exact feature names "
                            "provided by the model."
                        ),

                        parameters={

                            "type": "OBJECT",

                            "properties": {

                                "input_data": {

                                    "type": "STRING",

                                    "description": (
                                        "JSON object containing all "
                                        "required model input features."
                                    )
                                }
                            },

                            "required": [
                                "input_data"
                            ]
                        }
                    ),

                    # 6. INDIVIDUAL SHAP EXPLANATION

                    types.FunctionDeclaration(

                        name="explain_prediction",

                        description=(
                            "Explain an individual prediction using "
                            "SHAP values. Only call when the user "
                            "provides all required model input features."
                        ),

                        parameters={

                            "type": "OBJECT",

                            "properties": {

                                "input_data": {

                                    "type": "STRING",

                                    "description": (
                                        "JSON object containing all "
                                        "required model input features."
                                    )
                                }
                            },

                            "required": [
                                "input_data"
                            ]
                        }
                    )

                ]
            )
        ]

    # -------------------------------------------------
    # TOOL EXECUTION
    # -------------------------------------------------

    def execute_tool(self, tool_name, arguments):

        if tool_name == "get_model_metrics":

            return self.get_model_metrics()

        if tool_name == "get_feature_importance":

            return self.get_feature_importance()

        if tool_name == "compare_models":

            return self.compare_models()

        if tool_name == "get_model_coefficients":

            return self.get_model_coefficients()

        if tool_name == "predict":

            return self.predict(
                arguments.get("input_data", "{}")
            )

        if tool_name == "explain_prediction":

            return self.explain_prediction(
                arguments.get("input_data", "{}")
            )

        return {
            "error": f"Unknown tool: {tool_name}"
        }

    # -------------------------------------------------
    # SYSTEM PROMPT
    # -------------------------------------------------

    def build_system_prompt(self):

        feature_names = self.predictor.feature_columns

        context = {

            "run_id": self.run_id,

            "problem_type": self.project_data.get(
                "problem_type"
            ),

            "target_column": self.project_data.get(
                "target_column"
            ),

            "best_experiment": self.project_data.get(
                "best_experiment"
            ),

            "available_features": feature_names
        }

        return f"""
You are GraphOptix, an AI data science assistant.

You are answering questions about one specific completed workflow run.

Verified project context:

{json.dumps(context, indent=2, default=str)}

Rules:

1. Use the tools to retrieve actual metrics, model comparisons,
   feature importance and predictions.

2. Never invent metrics, scores, model names or feature importance.

3. For prediction requests, collect every required input feature.

4. The exact required feature names are:
   {feature_names}

5. Do not assume the dataset is a customer or student dataset.

6. Do not use hardcoded customer or student fields.

7. Explain whether the task is classification or regression.

8. Clearly distinguish actual model results from general advice.

9. If information is unavailable, say so.

10. Keep explanations clear, useful and technically accurate.

11. Never claim a prediction was executed unless the prediction
    tool returned a result.

12. For SHAP explanations, use the explain_prediction tool.

13. Explain that SHAP values describe model behaviour,
    not causation.

14. Do not fabricate prediction probabilities.

15. This conversation belongs to workflow run {self.run_id}.
"""

    # -------------------------------------------------
    # CHAT
    # -------------------------------------------------

    def chat(self, user_message):

        prompt = self.build_system_prompt()

        history_text = ""

        for item in self.conversation_history[-10:]:

            history_text += (
                f"\nUser: {item['user']}\n"
                f"Assistant: {item['assistant']}\n"
            )

        full_prompt = (

            prompt

            + "\nConversation history:\n"

            + history_text

            + "\nCurrent user message:\n"

            + user_message
        )

        contents = [

            types.Content(

                role="user",

                parts=[

                    types.Part.from_text(
                        text=full_prompt
                    )
                ]
            )
        ]

        answer = None

        try:

            # Maximum five tool-calling iterations.
            for _ in range(5):

                response = self.llm.generate_with_tools(

                    messages=contents,

                    tools=self.get_tools()
                )

                if not response.candidates:

                    answer = (
                        response.text
                        or "I couldn't generate a response."
                    )

                    break

                model_content = (
                    response.candidates[0].content
                )

                function_calls = [

                    part.function_call

                    for part in model_content.parts

                    if part.function_call
                ]

                # No function call: final text response.
                if not function_calls:

                    answer = (
                        response.text
                        or "I couldn't generate a response."
                    )

                    break

                contents.append(model_content)

                # Execute requested analytical tools.
                for function_call in function_calls:

                    arguments = dict(
                        function_call.args or {}
                    )

                    try:

                        result = self.execute_tool(
                            function_call.name,
                            arguments
                        )

                    except Exception as error:

                        result = {
                            "error": str(error)
                        }

                    contents.append(

                        types.Content(

                            role="user",

                            parts=[

                                types.Part.from_function_response(

                                    name=function_call.name,

                                    response={
                                        "result": result
                                    }
                                )
                            ]
                        )
                    )

            if answer is None:

                answer = (
                    "I could not complete the requested "
                    "tool operation. Please try again."
                )

        except Exception as error:

            print(
                f"\nGemini/Chatbot error: {error}"
            )

            answer = (
                "I encountered a temporary AI service error. "
                "Please try your question again."
            )

        # -------------------------------------------------
        # SAVE CONVERSATION HISTORY
        # -------------------------------------------------

        self.conversation_history.append({

            "user": user_message,

            "assistant": answer
        })

        self.conversation_history = (
            self.conversation_history[-10:]
        )

        return answer
