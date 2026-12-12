import os
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-flash-latest"


def ask_llm(prompt):
    if not os.environ.get("GEMINI_API_KEY"):
        return "LLM not connected. Set GEMINI_API_KEY in .env to get the written explanation."
    from google import genai
    client = genai.Client()
    return client.models.generate_content(model=MODEL, contents=prompt).text
