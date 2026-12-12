import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tools import ask_llm, load_corpus

docs = [d for d in load_corpus() if not d["id"].startswith("FIELD-NOTE")]
vectorizer = TfidfVectorizer(stop_words="english")
doc_vectors = vectorizer.fit_transform([d["text"] for d in docs])

severity_cards = json.load(open("outputs/severity_cards.json"))
rules_cards = []
for card in severity_cards:
    allowed = [i for i, d in enumerate(docs) if d["family"] in (card["machine_type"], None)]
    query = (f"{card['machine_type']} {' '.join(card['symptoms'])} {' '.join(card['likely_parts'])} "
             "inspection safety authorization sensor drift")
    scores = cosine_similarity(vectorizer.transform([query]), doc_vectors[allowed])[0]
    top = sorted(zip(scores, allowed), reverse=True)[:5]
    retrieved = [docs[i] for _, i in top]

    context = "\n\n".join(f"[{d['id']}]\n{d['text']}" for d in retrieved)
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
        "retrieved": [{"id": d["id"], "score": round(s, 2)} for (s, _), d in zip(top, retrieved)],
        "rules": ask_llm(prompt),
    })
    print(card["machine_id"], card["severity"], [r["id"] for r in rules_cards[-1]["retrieved"]])

json.dump(rules_cards, open("outputs/rules_cards.json", "w"), indent=2)
