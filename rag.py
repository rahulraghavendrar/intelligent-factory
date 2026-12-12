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

# 1. Load embedding model (same one used in ingest.py)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to the Qdrant collection made by ingest.py
vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME
)

# 3. Connect to Gemini (reads GEMINI_API_KEY from .env)
client = genai.Client()

# 4. Load the alert cards from level 1
with open("outputs/alert_cards.json", "r") as file:
    alerts = json.load(file)

answers = []

for alert in alerts:

    # 5. Severity
    if alert["risk_72h"] >= 0.7:
        severity = "HIGH"
    elif alert["risk_72h"] >= 0.3 or alert["anomaly"]:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    # 6. The question we search with
    question = f"{alert['machine_type']} {alert['machine_id']} vibration and temperature rising, what to check"

    # 7. Search 1: maintenance records of this machine only
    machine_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.machine_id", match=models.MatchValue(value=alert["machine_id"]))]
    )
    history = vectorstore.similarity_search(question, k=10, filter=machine_filter)

    # 8. Search 2: manuals of this machine type + general rules only
    manual_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.machine_type", match=models.MatchAny(any=[alert["machine_type"], "General"]))]
    )
    manuals = vectorstore.similarity_search(question, k=5, filter=manual_filter)

    # 9. Join the retrieved text into one block
    context = ""
    for doc in history + manuals:
        context = context + doc.page_content + "\n"

    # 10. Ask Gemini to answer using ONLY the retrieved text
    prompt = f"""
    Machine {alert['machine_id']} ({alert['machine_type']}) has a {alert['risk_72h']} chance of failing in 72 hours.
    Severity: {severity}.

    Using ONLY the records and manuals below, answer:
    1. Does the maintenance history support the alarm?
    2. Which part is most likely failing?
    3. What should be checked first, and what safety steps are needed?
    Mention the record ID for every point.

    {context}
    """

    response = client.models.generate_content(model="gemini-flash-latest", contents=prompt)

    # 11. Save the answer
    answers.append({
        "machine_id": alert["machine_id"],
        "severity": severity,
        "answer": response.text
    })

    print(alert["machine_id"], severity)
    print(response.text)

with open("outputs/rag_answers.json", "w") as file:
    json.dump(answers, file, indent=2)

print("RAG answers saved!")
