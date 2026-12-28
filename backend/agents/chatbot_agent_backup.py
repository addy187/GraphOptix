import json
from pathlib import Path

from google.genai import types

from backend.llm.gemini_client import GeminiClient
from backend.tools.prediction_tool import PredictionTool


class AutoDataScientistChatbot:

    def __init__(self):

        self.llm = GeminiClient()
        self.predictor = PredictionTool()

        self.conversation_history = []
        self.project_root = Path(__file__).resolve().parents[2]

        self.context = self.load_project_context()

    def load_project_context(self):

        report_path = (
            self.project_root
            / "reports"
            / "workflow_summary.json"
        )

        if not report_path.exists():
            return "No workflow report available."

        with open(report_path, "r") as file:
            return json.dumps(json.load(file), indent=2)

    def predict_customer(self, age, income, experience, education, city):

        customer = {
            "age": age,
            "income": income,
            "experience": experience,
            "education": education,
            "city": city
        }

        return self.predictor.predict(customer)

    def get_tools(self):

        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="predict_customer",
                        description=(
                            "Predict the class for a customer using "
                            "the trained machine learning model. "
                            "Use only when the user requests a prediction "
                            "and all five customer details are available."
                        ),
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "age": {
                                    "type": "NUMBER",
                                    "description": "Customer age"
                                },
                                "income": {
                                    "type": "NUMBER",
                                    "description": "Customer income"
                                },
                                "experience": {
                                    "type": "NUMBER",
                                    "description": "Years of experience"
                                },
                                "education": {
                                    "type": "STRING",
                                    "description": "Education level"
                                },
                                "city": {
                                    "type": "STRING",
                                    "description": "Customer city"
                                }
                            },
                            "required": [
                                "age",
                                "income",
                                "experience",
                                "education",
                                "city"
                            ]
                        }
                    )
                ]
            )
        ]

    def chat(self, user_message):

        messages = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=f"""
You are GraphOptix, an AI Data Scientist.

Use the project report to answer questions accurately.

Never invent results or metrics.

You can call predict_customer when the user requests a
customer prediction and all required details are available.

If details are missing, ask the user for them.
Never make up missing customer details.

Explain that model predictions are experimental because
the current sample dataset has a randomly generated target.

PROJECT REPORT:
{self.context}
"""
                    )
                ]
            )
        ]

        # Include previous conversation
        for exchange in self.conversation_history:

            messages.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=exchange["user"])
                    ]
                )
            )

            messages.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(text=exchange["assistant"])
                    ]
                )
            )

        messages.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=user_message)
                ]
            )
        )

        response = self.llm.generate_with_tools(
            messages,
            self.get_tools()
        )

        # Check whether Gemini requested a function
        function_calls = []

        if response.candidates:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    function_calls.append(part.function_call)

        if function_calls:

            call = function_calls[0]

            if call.name != "predict_customer":
                return "Requested tool is not supported."

            try:
                result = self.predict_customer(**dict(call.args))

                messages.append(response.candidates[0].content)

                messages.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=call.name,
                                response=result
                            )
                        ]
                    )
                )

                final_response = self.llm.generate_with_tools(
                    messages,
                    self.get_tools()
                )

                answer = final_response.text

            except Exception as error:
                answer = f"Prediction failed: {error}"

        else:
            answer = response.text or "I couldn't generate a response."

        self.conversation_history.append({
            "user": user_message,
            "assistant": answer
        })

        self.conversation_history = self.conversation_history[-10:]

        return answer