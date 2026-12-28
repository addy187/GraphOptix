
from backend.llm.gemini_client import GeminiClient

gemini = GeminiClient()

response = gemini.generate_response(
    "Introduce yourself as the AI assistant of GraphOptix "
    "in two short sentences."
)

print("\nGemini response:")
print(response)
