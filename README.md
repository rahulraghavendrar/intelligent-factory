# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
copy .env.example .env      (paste your Gemini key – optional)
run_all.bat                 (Mac / Linux: sh run_all.sh)
```
Without a Gemini key everything still runs; only the written explanations are skipped.
The first run downloads the embedding model from HuggingFace (about 90 MB).

## Files

| File | What it does | Output |
|---|---|---|
| `level1_identify.py` | Data quality rules → features → labels (CSV 1 + CSV 2) → Isolation Forest → LightGBM → ARIMA → GREEN / AMBER / RED | `outputs/alert_cards.json` |
| `rag.py` | Loads manuals, field notes and CSV 2 records → RecursiveCharacterTextSplitter → HuggingFace embeddings → Qdrant (in memory). Has `search()` and `ask_llm()`. Running it = rules agent | `outputs/rules_cards.json` |
| `severity.py` | Uses `search()` to get the machine's records and past failures of its type → severity, likely parts, cost → LLM explanation | `outputs/severity_cards.json` |

Run order: `level1_identify.py` → `severity.py` → `rag.py`

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 4 / 13,428
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. Level 1 has no LLM – same calculation every 6 hours.
2. Numbers (severity, cost, likely parts) are calculated in Python; the LLM only explains and cites.
3. Missing values are flagged, never treated as normal.
4. No leakage – component, cost, severity, downtime, status are never model inputs.
5. Manuals are filtered by machine family before search – the 5 family guides have identical text.
