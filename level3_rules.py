import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models
from tools import ask_llm, load_corpus

documents = [
    Document(page_content=d["text"], metadata={"id": d["id"], "family": d["family"] or "General"})
    for d in load_corpus() if not d["id"].startswith("FIELD-NOTE")
]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = QdrantVectorStore.from_documents(chunks, embeddings, location=":memory:", collection_name="manuals")
print("Documents:", len(documents), "| Chunks in Qdrant:", len(chunks))

severity_cards = json.load(open("outputs/severity_cards.json"))
rules_cards = []
for card in severity_cards:
    family_filter = models.Filter(must=[models.FieldCondition(
        key="metadata.family", match=models.MatchAny(any=[card["machine_type"], "General"]))])
    query = (f"{card['machine_type']} {', '.join(card['symptoms'])} {', '.join(card['likely_parts'])} "
             "what to check, safety steps, approval rules, sensor drift")
    results = store.similarity_search_with_score(query, k=5, filter=family_filter)

    context = "\n\n".join(f"[{doc.metadata['id']}]\n{doc.page_content}" for doc, score in results)
    prompt = f"""You are a plant maintenance and safety planner.
Machine {card['machine_id']} ({card['machine_type']}), severity {card['severity']}.
Symptoms: {', '.join(card['symptoms'])}. Likely parts: {card['likely_parts']}.

Use ONLY the documents below. Write three short sections:
CHECK FIRST, SAFETY STEPS, NOT ALLOWED.
Put the document ID in brackets after every line. If the documents do not cover something, say so.

Documents:
{context}"""

    rules_cards.append({
        "machine_id": card["machine_id"],
        "severity": card["severity"],
        "retrieved": [{"id": doc.metadata["id"], "score": round(score, 2)} for doc, score in results],
        "rules": ask_llm(prompt),
    })
    print(card["machine_id"], card["severity"], [r["id"] for r in rules_cards[-1]["retrieved"]])

json.dump(rules_cards, open("outputs/rules_cards.json", "w"), indent=2)
