import os
import json
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

load_dotenv()

# 1. Manuals, rules and field notes from the corpus -> Documents
documents = []
corpus = open("data/03_engineering_knowledge_corpus.txt", encoding="utf-8").read()
for block in corpus.split("=== DOCUMENT ID: ")[1:]:
    doc_id, text = block.split(" ===", 1)
    fields = dict(line.split(": ", 1) for line in text.strip().splitlines() if ": " in line)
    documents.append(Document(page_content=text.strip(), metadata={
        "doc_id": doc_id,
        "source": "field_note" if doc_id.startswith("FIELD") else "manual",
        "family": fields.get("Equipment family", "General"),
        "machine_id": fields.get("Machine", ""),
        "time": pd.Timestamp(fields["Date"]).timestamp() if "Date" in fields else 0,
    }))

# 2. Maintenance records from CSV 2 -> Documents
events = pd.read_csv("data/02_maintenance_and_incidents.csv", parse_dates=["event_timestamp"])
types = pd.read_csv("data/01_machine_sensor_history.csv").drop_duplicates("machine_id").set_index("machine_id")["machine_type"]
for r in events.itertuples():
    text = (f"{r.record_id}: {r.record_type} on {r.machine_id} ({types[r.machine_id]}) on {r.event_timestamp.date()}, "
            f"part {r.component}, downtime {r.downtime_hours} h, cost Rs {r.recorded_cost_inr}. "
            f"Note: {r.technician_observation} Status: {r.status}.")
    documents.append(Document(page_content=text, metadata={
        "doc_id": r.record_id, "source": "maintenance", "family": types[r.machine_id],
        "machine_id": r.machine_id, "time": r.event_timestamp.timestamp(), "record_type": r.record_type,
        "component": r.component, "cost": int(r.recorded_cost_inr), "downtime": int(r.downtime_hours),
    }))

# 3. Split -> embed -> store in Qdrant
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = QdrantVectorStore.from_documents(chunks, embeddings, location=":memory:", collection_name="factory")


# 4. Search Qdrant: closest k chunks whose metadata matches the filters
def search(query, k=5, before=None, **filters):
    must = [models.FieldCondition(key="metadata." + key, match=models.MatchAny(any=values))
            for key, values in filters.items()]
    if before:
        must.append(models.FieldCondition(key="metadata.time", range=models.Range(lt=before)))
    return store.similarity_search(query, k=k, filter=models.Filter(must=must))


# 5. Ask Gemini (skipped if there is no key in .env)
def ask_llm(prompt):
    if not os.getenv("GEMINI_API_KEY"):
        return "Set GEMINI_API_KEY in .env to get the written answer."
    from google import genai
    return genai.Client().models.generate_content(model="gemini-flash-latest", contents=prompt).text


# 6. Rules agent: for each severity card, find the right manuals and write the rules
if __name__ == "__main__":
    rules = []
    for card in json.load(open("outputs/severity_cards.json")):
        docs = search(f"{card['machine_type']} {' '.join(card['symptoms'])} what to check, safety, approval, sensor drift",
                      k=5, source=["manual"], family=[card["machine_type"], "General"])
        context = "\n\n".join(f"[{d.metadata['doc_id']}] {d.page_content}" for d in docs)
        answer = ask_llm(f"Using ONLY these documents, write CHECK FIRST, SAFETY STEPS and NOT ALLOWED for "
                         f"{card['machine_id']} ({card['machine_type']}). Cite the document ID on every line.\n\n{context}")
        rules.append({"machine_id": card["machine_id"], "documents": [d.metadata["doc_id"] for d in docs], "rules": answer})
        print(card["machine_id"], rules[-1]["documents"])
    json.dump(rules, open("outputs/rules_cards.json", "w"), indent=2)
