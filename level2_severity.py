import os
import json
from pathlib import Path
from collections import Counter

import pandas as pd
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from tools import ask_llm

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "outputs" / "alert_cards.json"
OUTPUT_FILE = BASE_DIR / "outputs" / "severity_cards.json"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory_corpus")

SYMPTOMS = {
    "vibration": "vibration increase",
    "temperature": "temperature increase",
    "motor": "motor current increase",
    "rpm": "speed drop",
    "anomaly": "unusual behaviour"
}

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

# 3. Load the alert cards from level 1
with open(INPUT_FILE, "r") as file:
    alert_cards = json.load(file)

severity_cards = []

for card in alert_cards:
    now = int(pd.Timestamp(card["time"]).timestamp())
    symptoms = sorted({SYMPTOMS[r.split("_")[0]] for r in card["top_reasons"] if r.split("_")[0] in SYMPTOMS})
    query = f"{card['machine_type']} {', '.join(symptoms)}"

    # 4. Retrieve this machine's own maintenance records and field notes (only from before "now")
    history_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.machine_id", match=models.MatchValue(value=card["machine_id"])),
        models.FieldCondition(key="metadata.time", range=models.Range(lt=now))
    ])
    history = vectorstore.similarity_search(query, k=20, filter=history_filter)

    # 5. Retrieve past failures of the same machine type (only from before "now")
    failure_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.family", match=models.MatchValue(value=card["machine_type"])),
        models.FieldCondition(key="metadata.record_type", match=models.MatchValue(value="Failure")),
        models.FieldCondition(key="metadata.time", range=models.Range(lt=now))
    ])
    failures = vectorstore.similarity_search(query, k=50, filter=failure_filter)

    # 6. Calculate likely parts, cost and downtime from the retrieved failures
    likely_parts, cost_if_fails, downtime_if_fails = {}, None, None
    if failures:
        parts = Counter(doc.metadata["component"] for doc in failures)
        likely_parts = {part: round(count / len(failures) * 100) for part, count in parts.most_common(3)}
        cost_if_fails = round(sum(doc.metadata["cost"] for doc in failures) / len(failures))
        downtime_if_fails = round(sum(doc.metadata["downtime"] for doc in failures) / len(failures), 1)

    # 7. Severity level = urgency (how soon) + impact (how important the machine is)
    danger = card["hours_until_danger"]
    if card["risk_72h"] >= 0.7 or (danger is not None and danger <= 24):
        urgency = 3
    elif card["risk_72h"] >= 0.3 or card["anomaly"] or danger is not None:
        urgency = 2
    else:
        urgency = 1
    impact = {"High": 3, "Medium": 2, "Low": 1}[card["criticality"]]
    score = urgency + impact
    level = "CRITICAL" if score >= 5 else "HIGH" if score == 4 else "MEDIUM" if score == 3 else "LOW"

    # 8. Ask the LLM to explain, using ONLY the retrieved records
    context = "\n\n".join(f"[{doc.metadata['doc_id']}]\n{doc.page_content}" for doc in history)
    prompt = f"""You are a maintenance reliability engineer.
Machine {card['machine_id']} ({card['machine_type']}, {card['plant']}) has a {card['risk_72h']:.0%} chance of failing within 72 hours.
Sensor symptoms: {', '.join(symptoms)}. Sensor trust score: {card['trust_score']}.
Calculated severity: {level}. If it fails: about Rs {cost_if_fails} and {downtime_if_fails} hours of downtime.
Parts that usually fail on this machine type (%): {likely_parts}

Records for this machine (field notes are unverified):
{context or 'none'}

In at most 5 short bullets:
1. Does the evidence support the alarm?
2. Which notes conflict with the sensors, and how much should we trust them?
3. Which part is most likely failing, and why?
Cite record IDs. Do not invent numbers."""

    severity_cards.append({
        "machine_id": card["machine_id"],
        "machine_type": card["machine_type"],
        "time": card["time"],
        "severity": level,
        "risk_72h": card["risk_72h"],
        "symptoms": symptoms,
        "likely_parts": likely_parts,
        "cost_if_fails": cost_if_fails,
        "downtime_if_fails": downtime_if_fails,
        "evidence": [doc.metadata["doc_id"] for doc in history],
        "explanation": ask_llm(prompt)
    })

    print(card["machine_id"], level, likely_parts, "evidence:", severity_cards[-1]["evidence"])

# 9. Save the severity cards for the rules agent
with open(OUTPUT_FILE, "w") as file:
    json.dump(severity_cards, file, indent=2)

print("Severity cards saved!")
