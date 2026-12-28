from backend.agents.chatbot_agent import AutoDataScientistChatbot


chatbot = AutoDataScientistChatbot()

print("\n🤖 GraphOptix Chatbot")
print("Type 'exit' to stop.\n")

while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    if not question:
        continue

    try:
        answer = chatbot.chat(question)

        print("\nGraphOptix:", answer)
        print()

    except Exception as error:

        print("\nTemporary AI service error.")
        print("Your prediction model is still available.")
        print("Please retry your question.")
        print(f"Details: {error}\n")