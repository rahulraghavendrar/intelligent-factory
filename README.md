# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
docker run -d -p 6333:6333 qdrant/qdrant     (starts Qdrant)
copy .env.example .env                        (paste your Gemini key – optional)
run_all.bat                                   (Mac / Linux: sh run_all.sh)
```
Without a Gemini key everything still runs; only the written explanations are skipped.
The first run downloads the embedding model from HuggingFace (about 90 MB).

## Files (run in this order)

| File | What it does | Output |
|---|---|---|
| `level1_identify.py` | Data quality rules → features → labels (CSV 1 + CSV 2) → Isolation Forest → LightGBM → ARIMA → GREEN / AMBER / RED | `outputs/alert_cards.json` |
| `ingest.py` | CSV 2 records + corpus → Documents → RecursiveCharacterTextSplitter → HuggingFace embeddings → Qdrant | Qdrant collection `factory` |
| `severity.py` | Retrieves the machine's records and past failures of its type from Qdrant → severity, likely parts, cost → LLM explanation | `outputs/severity_cards.json` |
| `rules.py` | Retrieves the manuals for the machine type + general rules from Qdrant → LLM writes checks, safety steps, not allowed | `outputs/rules_cards.json` |

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 4 / 13,428
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. Level 1 has no LLM – same calculation every 6 hours.
2. Numbers (severity, cost, likely parts) are calculated in Python; the LLM only explains and cites.
3. Missing values are flagged, never treated as normal.
4. No leakage – component, cost, severity, downtime, status are never model inputs.
5. Manuals are filtered by machine family before search – the 5 family guides have identical text.
