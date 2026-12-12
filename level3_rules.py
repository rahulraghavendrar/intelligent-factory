import os
import json
from pathlib import Path

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from tools import ask_llm

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "severity_cards.json"
OUTPUT_FILE = BASE_DIR / "outputs" / "rules_cards.json"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory_corpus")

# 1. Load embedding model (must be the same model used in rag/ingest.py)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to the existing Qdrant collection
vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

# 3. Load the severity cards from level 2
with open(INPUT_FILE, "r") as file:
    severity_cards = json.load(file)

rules_cards = []

for card in severity_cards:

    # 4. Only search manuals of this machine's family + general rules, never field notes
    search_filter = models.Filter(
        must=[models.FieldCondition(
            key="metadata.family",
            match=models.MatchAny(any=[card["machine_type"], "General"])
        )],
        must_not=[models.FieldCondition(
            key="metadata.category",
            match=models.MatchValue(value="Field observation")
        )]
    )

    # 5. Build the question and retrieve the 5 closest chunks
    query = (
        f"{card['machine_type']} {', '.join(card['symptoms'])} {', '.join(card['likely_parts'])} "
        "what to check, safety steps, approval rules, sensor drift"
    )

    results = vectorstore.similarity_search_with_score(query, k=5, filter=search_filter)

    context = "\n\n".join(
        f"[{doc.metadata['doc_id']}]\n{doc.page_content}" for doc, score in results
    )

    # 6. Ask the LLM to answer using ONLY the retrieved chunks
    prompt = f"""You are a plant maintenance and safety planner.
Machine {card['machine_id']} ({card['machine_type']}), severity {card['severity']}.
Symptoms: {', '.join(card['symptoms'])}. Likely parts: {card['likely_parts']}.

Use ONLY the documents below. Write three short sections:
CHECK FIRST, SAFETY STEPS, NOT ALLOWED.
Put the document ID in brackets after every line. If the documents do not cover something, say so.

Documents:
{context}"""

    rules_cards.append({
        "machine_id": card["machine_id"],
        "severity": card["severity"],
        "retrieved": [
            {"doc_id": doc.metadata["doc_id"], "score": round(score, 2)} for doc, score in results
        ],
        "rules": ask_llm(prompt)
    })

    print(card["machine_id"], card["severity"], [r["doc_id"] for r in rules_cards[-1]["retrieved"]])

# 7. Save the rules cards for the digital twin
with open(OUTPUT_FILE, "w") as file:
    json.dump(rules_cards, file, indent=2)

print("Rules cards saved!")
