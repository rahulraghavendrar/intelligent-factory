import os
import json
import pandas as pd
from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models
load_dotenv()
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory")
NOW = pd.Timestamp("2026-09-08 12:00")
df = pd.read_csv("data/processed/anomaly_data.csv", parse_dates=["timestamp"])
last_day = df[(df["timestamp"] <= NOW) & (df["timestamp"] > NOW - pd.Timedelta(days=1))]
alerts = last_day.groupby(["machine_id", "machine_type"], as_index=False).agg(
    anomaly_count=("anomaly", "sum"),
    anomaly_score=("anomaly_score", "min")
)
alerts = alerts[alerts["anomaly_count"] > 0].sort_values("anomaly_score")
print("Machines flagged by Isolation Forest:", len(alerts))
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    path="qdrant_db",
    collection_name=COLLECTION_NAME
)
answers = []
for _, alert in alerts.iterrows():
    if alert["anomaly_count"] >= 3:
        severity = "HIGH"
    else:
        severity = "MEDIUM"
    question = f"{alert['machine_type']} {alert['machine_id']} vibration and temperature rising, what to check"
    machine_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.machine_id", match=models.MatchValue(value=alert["machine_id"]))]
    )
    history = vectorstore.similarity_search(question, k=10, filter=machine_filter)
    manual_filter = models.Filter(
        must=[models.FieldCondition(key="metadata.machine_type", match=models.MatchAny(any=[alert["machine_type"], "General"]))]
    )
    manuals = vectorstore.similarity_search(question, k=5, filter=manual_filter)
    context = ""
    for doc in history + manuals:
        context = context + doc.page_content + "\n"
    prompt = f"""
    Machine {alert['machine_id']} ({alert['machine_type']}) had {alert['anomaly_count']} of its last 4 sensor readings flagged as anomalies by Isolation Forest.
    Severity: {severity}.
    Using ONLY the records and manuals below, answer:
    1. Does the maintenance history support the alarm?
    2. Which part is most likely failing?
    3. What should be checked first, and what safety steps are needed?
    Mention the record ID for every point.
    {context}
    """
    if os.getenv("GEMINI_API_KEY"):
        client = genai.Client()
        answer = client.models.generate_content(model="gemini-flash-latest", contents=prompt).text
    else:
        answer = "Add GEMINI_API_KEY to .env to get the written answer."
    answers.append({
        "machine_id": alert["machine_id"],
        "machine_type": alert["machine_type"],
        "anomaly_count": int(alert["anomaly_count"]),
        "anomaly_score": round(alert["anomaly_score"], 3),
        "severity": severity,
        "records_found": [doc.metadata["record_id"] for doc in history],
        "manuals_found": [doc.metadata["record_id"] for doc in manuals],
        "answer": answer
    })
    print(alert["machine_id"], severity, [doc.metadata["record_id"] for doc in history])
    print(answer)
os.makedirs("outputs", exist_ok=True)
with open("outputs/rag_answers.json", "w") as file:
    json.dump(answers, file, indent=2)
vectorstore.client.close()
print("RAG answers saved!")
