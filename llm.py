import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

REFUSAL = "Sorry, something went wrong."
SYSTEM_PROMPT = """Answer the user's question using the provided context. Keep answers concise and helpful."""
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.1
GROQ_MODEL = "llama-3.1-8b-instant"


def answer(context: str, question: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return REFUSAL
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        reply = completion.choices[0].message.content
        return (reply.strip() or REFUSAL) if reply else REFUSAL
    except Exception as e:
        print(f"[ERROR] {e}")
        return REFUSAL
