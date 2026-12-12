# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
docker run -d -p 6333:6333 qdrant/qdrant     (starts Qdrant)
copy .env.example .env                        (paste your Gemini key)
run_all.bat                                   (Mac / Linux: sh run_all.sh)
```
The first run downloads the embedding model from HuggingFace (about 90 MB).

## Files (run in this order)

| File | What it does | Output |
|---|---|---|
| `data_prep.py` | Team notebook as a script: load → clean → fill missing → join CSV 1 + CSV 2 (24 h label) → EDA charts | `data/processed/*.csv`, `outputs/eda/*.png` |
| `level1_identify.py` | Data quality rules → features → labels (CSV 1 + CSV 2) → Isolation Forest → LightGBM → ARIMA → GREEN / AMBER / RED | `outputs/alert_cards.json` |
| `ingest.py` | CSV 2 records (before "now") + manuals → Documents → RecursiveCharacterTextSplitter → HuggingFace embeddings → Qdrant | Qdrant collection `factory` |
| `rag.py` | For each alert: severity (simple rule) → search Qdrant for the machine's records + its manuals → Gemini explains history, likely part, checks and safety steps | `outputs/rag_answers.json` |

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 4 / 13,428
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. Level 1 has no LLM – same calculation every 6 hours.
2. Numbers (severity, cost, likely parts) are calculated in Python; the LLM only explains and cites.
3. Missing values are flagged, never treated as normal.
4. No leakage – component, cost, severity, downtime, status are never model inputs.
5. Manuals are filtered by machine family before search – the 5 family guides have identical text.
