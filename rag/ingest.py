import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_FILE = BASE_DIR / "data" / "03_engineering_knowledge_corpus.txt"
EVENTS_FILE = BASE_DIR / "data" / "02_maintenance_and_incidents.csv"
SENSOR_FILE = BASE_DIR / "data" / "01_machine_sensor_history.csv"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory_corpus")

documents = []

# 1. Load the corpus text (manuals, field notes, rules)
with open(CORPUS_FILE, "r", encoding="utf-8") as file:
    text = file.read()

# 2. Convert each DOCUMENT ID block into a LangChain Document
for block in text.split("=== DOCUMENT ID: ")[1:]:
    doc_id, body = block.split(" ===", 1)

    fields = {}
    for line in body.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()

    date = fields.get("Date", "")

    documents.append(
        Document(
            page_content=body.strip(),
            metadata={
                "doc_id": doc_id.strip(),
                "source": "field_note" if doc_id.startswith("FIELD-NOTE") else "manual",
                "family": fields.get("Equipment family", "General"),
                "machine_id": fields.get("Machine", ""),
                "time": int(pd.Timestamp(date).timestamp()) if date else 0
            }
        )
    )

# 3. Convert each maintenance record (CSV 2) into a LangChain Document
events = pd.read_csv(EVENTS_FILE, parse_dates=["event_timestamp"])
machine_types = pd.read_csv(SENSOR_FILE).drop_duplicates("machine_id").set_index("machine_id")["machine_type"]

for row in events.itertuples():
    content = "\n".join([
        f"Record: {row.record_id}",
        f"Machine: {row.machine_id} ({machine_types[row.machine_id]})",
        f"Date: {row.event_timestamp.date()}",
        f"Type: {row.record_type}",
        f"Component: {row.component}",
        f"Severity: {row.severity}",
        f"Downtime: {row.downtime_hours} hours",
        f"Cost: Rs {row.recorded_cost_inr}",
        f"Technician note: {row.technician_observation}",
        f"Status: {row.status}"
    ])

    documents.append(
        Document(
            page_content=content,
            metadata={
                "doc_id": row.record_id,
                "source": "maintenance",
                "family": machine_types[row.machine_id],
                "machine_id": row.machine_id,
                "time": int(row.event_timestamp.timestamp()),
                "record_type": row.record_type,
                "component": row.component,
                "cost": int(row.recorded_cost_inr),
                "downtime": int(row.downtime_hours)
            }
        )
    )

print("Total documents:", len(documents))

# 4. Chunking (every document here is under 500 characters, so each stays one chunk)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 5. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 6. Store embeddings in Qdrant (force_recreate = start fresh on every run)
vectorstore = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    force_recreate=True
)

print("Ingestion completed successfully!")
