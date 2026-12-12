import os

import pandas as pd
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory")

# 1. Load data
sensors = pd.read_csv("data/01_machine_sensor_history.csv")
events = pd.read_csv("data/02_maintenance_and_incidents.csv")
with open("data/03_engineering_knowledge_corpus.txt", "r", encoding="utf-8") as file:
    corpus = file.read()

machine_types = dict(zip(sensors["machine_id"], sensors["machine_type"]))

documents = []

# 2. Convert every maintenance record (CSV 2) into a Document
for _, row in events.iterrows():
    content = f"""
    Record: {row['record_id']}
    Machine: {row['machine_id']} ({machine_types[row['machine_id']]})
    Date: {row['event_timestamp']}
    Type: {row['record_type']}
    Component: {row['component']}
    Downtime: {row['downtime_hours']} hours
    Cost: Rs {row['recorded_cost_inr']}
    Technician note: {row['technician_observation']}
    Status: {row['status']}
    """

    documents.append(
        Document(
            page_content=content,
            metadata={
                "doc_id": row["record_id"],
                "source": "maintenance",
                "machine_id": row["machine_id"],
                "machine_type": machine_types[row["machine_id"]],
                "record_type": row["record_type"],
                "component": row["component"],
                "cost": int(row["recorded_cost_inr"]),
                "time": pd.Timestamp(row["event_timestamp"]).timestamp()
            }
        )
    )

# 3. Convert every corpus document (manuals, rules, field notes) into a Document
for block in corpus.split("=== DOCUMENT ID: ")[1:]:
    doc_id, text = block.split(" ===", 1)

    machine_type = "General"
    machine_id = ""
    date = ""
    for line in text.splitlines():
        if line.startswith("Equipment family:"):
            machine_type = line.split(": ")[1]
        if line.startswith("Machine:"):
            machine_id = line.split(": ")[1]
        if line.startswith("Date:"):
            date = line.split(": ")[1]

    documents.append(
        Document(
            page_content=text.strip(),
            metadata={
                "doc_id": doc_id,
                "source": "field_note" if doc_id.startswith("FIELD-NOTE") else "manual",
                "machine_id": machine_id,
                "machine_type": machine_type,
                "time": pd.Timestamp(date).timestamp() if date else 0
            }
        )
    )

print("Total documents:", len(documents))

# 4. Chunking (every document is under 500 characters, so each stays one chunk)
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

# 6. Store embeddings in Qdrant
vectorstore = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    force_recreate=True
)

print("Ingestion completed successfully!")
