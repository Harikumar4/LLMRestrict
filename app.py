import rag
import llm


def main():
    print("sklearn Chatbot (type 'quit' to exit)")
    print("-" * 40)
    while True:
        question = input("\nYou: ").strip()
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break
        context = rag.retrieve(question)
        if context is None:
            print("\nBot: Sorry, I can only answer questions about scikit-learn.")
        else:
            response = llm.answer(context, question)
            print(f"\nBot: {response}")


if __name__ == "__main__":
    main()
