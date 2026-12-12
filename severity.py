import os
import json
from collections import Counter

import pandas as pd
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

# 2. Load the alert cards from level 1
with open("outputs/alert_cards.json", "r") as file:
    alerts = json.load(file)

severity_cards = []

for alert in alerts:
    now = pd.Timestamp(alert["time"]).timestamp()

    # 3. Retrieve this machine's past records and field notes
    machine_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.machine_id", match=models.MatchValue(value=alert["machine_id"])),
        models.FieldCondition(key="metadata.time", range=models.Range(lt=now))
    ])
    history = vectorstore.similarity_search(alert["machine_type"], k=20, filter=machine_filter)

    # 4. Retrieve past failures of the same machine type
    failure_filter = models.Filter(must=[
        models.FieldCondition(key="metadata.machine_type", match=models.MatchValue(value=alert["machine_type"])),
        models.FieldCondition(key="metadata.record_type", match=models.MatchValue(value="Failure")),
        models.FieldCondition(key="metadata.time", range=models.Range(lt=now))
    ])
    failures = vectorstore.similarity_search(alert["machine_type"], k=50, filter=failure_filter)

    # 5. Count which part failed most often and the average cost
    parts = Counter()
    total_cost = 0
    for doc in failures:
        parts[doc.metadata["component"]] += 1
        total_cost += doc.metadata["cost"]
    average_cost = round(total_cost / len(failures)) if failures else 0

    # 6. Severity = urgency (how soon) + impact (how important the machine is)
    if alert["risk_72h"] >= 0.7:
        urgency = 3
    elif alert["risk_72h"] >= 0.3 or alert["anomaly"]:
        urgency = 2
    else:
        urgency = 1

    impact = {"High": 3, "Medium": 2, "Low": 1}[alert["criticality"]]
    score = urgency + impact

    if score >= 5:
        severity = "CRITICAL"
    elif score == 4:
        severity = "HIGH"
    elif score == 3:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    # 7. Ask the LLM to explain, using only the retrieved records
    evidence = "\n".join(doc.page_content for doc in history)
    prompt = f"""
    Machine {alert['machine_id']} ({alert['machine_type']}) has a {alert['risk_72h']:.0%} chance of failing in 72 hours.
    Severity: {severity}. Parts that usually fail on this machine type: {dict(parts)}.
    Using ONLY the records below, say if they support the alarm, which notes conflict,
    and which part is likely failing. Cite the record IDs.

    {evidence}
    """

    if os.getenv("GEMINI_API_KEY"):
        client = genai.Client()
        explanation = client.models.generate_content(model="gemini-flash-latest", contents=prompt).text
    else:
        explanation = "Add GEMINI_API_KEY to .env to get the explanation."

    severity_cards.append({
        "machine_id": alert["machine_id"],
        "machine_type": alert["machine_type"],
        "severity": severity,
        "symptoms": [reason.split("_")[0] for reason in alert["top_reasons"]],
        "likely_parts": dict(parts.most_common(3)),
        "cost_if_fails": average_cost,
        "evidence": [doc.metadata["doc_id"] for doc in history],
        "explanation": explanation
    })

    print(alert["machine_id"], severity, dict(parts.most_common(3)), "Rs", average_cost)

# 8. Save the severity cards
with open("outputs/severity_cards.json", "w") as file:
    json.dump(severity_cards, file, indent=2)

print("Severity cards saved!")
