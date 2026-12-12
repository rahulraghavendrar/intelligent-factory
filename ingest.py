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
NOW = "2026-09-08T12:00"

# 1. Load data
events = pd.read_csv("data/02_maintenance_and_incidents.csv")

with open("data/03_engineering_knowledge_corpus.txt", "r", encoding="utf-8") as file:
    corpus = file.read()

documents = []

# 2. Convert maintenance records (CSV 2) into Documents
for _, row in events.iterrows():
    if row["event_timestamp"] >= NOW:
        continue

    content = f"""
    Record: {row['record_id']}
    Machine: {row['machine_id']}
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
                "record_id": row["record_id"],
                "machine_id": row["machine_id"]
            }
        )
    )

# 3. Convert manuals and rules (corpus) into Documents
for block in corpus.split("=== DOCUMENT ID: ")[1:]:
    doc_id, text = block.split(" ===", 1)

    if doc_id.startswith("FIELD-NOTE"):
        continue

    machine_type = "General"
    for line in text.splitlines():
        if line.startswith("Equipment family:"):
            machine_type = line.split(": ")[1]

    documents.append(
        Document(
            page_content=text,
            metadata={
                "record_id": doc_id,
                "machine_type": machine_type
            }
        )
    )

print("Total documents:", len(documents))

# 4. Chunking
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
