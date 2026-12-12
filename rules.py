import os
import json

from dotenv import load_dotenv
from google import genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory")

# 1. Connect to Qdrant
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

# 2. Load the severity cards
with open("outputs/severity_cards.json", "r") as file:
    cards = json.load(file)

rules_cards = []

for card in cards:

    # 3. Retrieve the manuals for this machine type + the general rules
    manual_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.source", match=models.MatchValue(value="manual")),
        models.FieldCondition(key="metadata.machine_type", match=models.MatchAny(any=[card["machine_type"], "General"]))
    ])
    question = f"{card['machine_type']} {' '.join(card['symptoms'])} what to check, safety steps, approval, sensor drift"
    manuals = vectorstore.similarity_search(question, k=5, filter=manual_filter)

    # 4. Ask the LLM to write the rules, using only the retrieved manuals
    context = "\n\n".join(f"[{doc.metadata['doc_id']}] {doc.page_content}" for doc in manuals)
    prompt = f"""
    Using ONLY the documents below, write CHECK FIRST, SAFETY STEPS and NOT ALLOWED
    for machine {card['machine_id']} ({card['machine_type']}). Cite the document ID on every line.

    {context}
    """

    if os.getenv("GEMINI_API_KEY"):
        client = genai.Client()
        rules = client.models.generate_content(model="gemini-flash-latest", contents=prompt).text
    else:
        rules = "Add GEMINI_API_KEY to .env to get the rules."

    rules_cards.append({
        "machine_id": card["machine_id"],
        "documents": [doc.metadata["doc_id"] for doc in manuals],
        "rules": rules
    })

    print(card["machine_id"], [doc.metadata["doc_id"] for doc in manuals])

# 5. Save the rules cards
with open("outputs/rules_cards.json", "w") as file:
    json.dump(rules_cards, file, indent=2)

print("Rules cards saved!")
