
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types


class GeminiClient:

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")

        self.client = genai.Client(api_key=api_key)

        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

    def _retry_request(self, request_function):

        for attempt in range(3):

            try:
                return request_function()

            except Exception as exc:

                error_message = str(exc).upper()

                temporary_errors = [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL",
                    "502",
                    "504"
                ]

                is_temporary = any(
                    error in error_message
                    for error in temporary_errors
                )

                if not is_temporary or attempt == 2:
                    raise

                wait_time = 2 ** (attempt + 1)

                print(
                    f"Gemini temporarily unavailable. "
                    f"Attempt {attempt + 1}/3 failed. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

    def generate_response(self, prompt):

        response = self._retry_request(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=prompt
            )
        )

        return response.text

    def generate_with_tools(self, messages, tools):

        response = self._retry_request(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=messages,
                config=types.GenerateContentConfig(
                    tools=tools,
                    automatic_function_calling=(
                        types.AutomaticFunctionCallingConfig(
                            disable=True
                        )
                    )
                )
            )
        )

        return response
