# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
docker run -d -p 6333:6333 qdrant/qdrant      (starts the Qdrant vector database)
copy .env.example .env                         (then paste your Gemini key into .env – optional)
run_all.bat                                    (Mac / Linux: sh run_all.sh)
```
Without a Gemini key, levels 2–3 still retrieve and calculate everything; only the written explanation is skipped.
The first run of level 3 downloads the embedding model from HuggingFace (about 90 MB, needs internet).

## Files

| File | What it does | Output |
|---|---|---|
| `level1_identify.py` | Rules (data quality) → features → labels (CSV 1 + CSV 2) → Isolation Forest → LightGBM → ARIMA → GREEN / AMBER / RED | `outputs/alert_cards.json` |
| `rag/ingest.py` | Loads the corpus (manuals, field notes, rules) + every CSV 2 maintenance record → RecursiveCharacterTextSplitter → HuggingFace embeddings (all-MiniLM-L6-v2) → Qdrant collection `factory_corpus` | Qdrant |
| `level2_severity.py` | RAG: retrieves the machine's own records + field notes and past failures of the same machine type from Qdrant → calculates severity, likely parts, cost at stake → LLM explains with record IDs | `outputs/severity_cards.json` |
| `level3_rules.py` | RAG: retrieves the manuals of the machine's family + general rules from Qdrant → checks, safety steps, constraints with citations | `outputs/rules_cards.json` |
| `tools.py` | `ask_llm()` – sends a prompt to Gemini | – |

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 4 / 13,428
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. Level 1 has no LLM – same calculation every 6 hours.
2. Numbers (severity, cost, likely parts) are calculated in Python; the LLM only explains and cites.
3. Missing values are flagged, never treated as normal.
4. No leakage – component, cost, severity, downtime, status are never model inputs.
5. Manuals are filtered by machine family before search – the 5 family guides have identical text.
