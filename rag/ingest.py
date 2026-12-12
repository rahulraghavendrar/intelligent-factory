import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "03_engineering_knowledge_corpus.txt"

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "factory_corpus")

# 1. Load the corpus text
with open(DATA_FILE, "r", encoding="utf-8") as file:
    text = file.read()

# 2. Convert each DOCUMENT ID block into a LangChain Document
documents = []

for block in text.split("=== DOCUMENT ID: ")[1:]:
    doc_id, body = block.split(" ===", 1)

    fields = {}
    for line in body.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()

    documents.append(
        Document(
            page_content=body.strip(),
            metadata={
                "doc_id": doc_id.strip(),
                "family": fields.get("Equipment family", "General"),
                "category": fields.get("Document category", fields.get("Category", "")),
                "machine_id": fields.get("Machine", ""),
                "date": fields.get("Date", "")
            }
        )
    )

print("Total documents:", len(documents))

# 3. Chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 4. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Store embeddings in Qdrant (force_recreate = start fresh on every run)
vectorstore = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    force_recreate=True
)

print("Ingestion completed successfully!")
