import os
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-flash-latest"


def ask_llm(prompt):
    if not os.environ.get("GEMINI_API_KEY"):
        return "LLM not connected. Set GEMINI_API_KEY to get the written explanation."
    from google import genai
    client = genai.Client()
    return client.models.generate_content(model=MODEL, contents=prompt).text


def load_corpus(path="data/03_engineering_knowledge_corpus.txt"):
    text = open(path, encoding="utf-8").read()
    docs = []
    for block in text.split("=== DOCUMENT ID: ")[1:]:
        doc_id, body = block.split(" ===", 1)
        fields = {}
        for line in body.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip()] = value.strip()
        docs.append({
            "id": doc_id.strip(),
            "family": fields.get("Equipment family"),
            "machine": fields.get("Machine"),
            "date": fields.get("Date"),
            "text": body.strip(),
        })
    return docs
