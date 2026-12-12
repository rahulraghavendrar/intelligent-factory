# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
set GEMINI_API_KEY=your_key        (Windows, optional – without it levels 2-3 still retrieve evidence, only the written explanation is skipped)
run_all.bat                        (Mac / Linux: sh run_all.sh)
```
The first run of level 3 downloads the embedding model from HuggingFace (about 90 MB, needs internet).

## Files

| File | What it does | Output |
|---|---|---|
| `level1_identify.py` | Rules (data quality) → features → labels (CSV 1 + CSV 2) → Isolation Forest → LightGBM → ARIMA → GREEN / AMBER / RED | `outputs/alert_cards.json` |
| `level2_severity.py` | RAG over CSV 2 history + field notes → severity level, likely parts, cost at stake, LLM explanation | `outputs/severity_cards.json` |
| `level3_rules.py` | LangChain RAG over the manuals: RecursiveCharacterTextSplitter → HuggingFace embeddings (all-MiniLM-L6-v2) → Qdrant (in memory), filtered by machine family → checks, safety steps, constraints with citations | `outputs/rules_cards.json` |
| `tools.py` | `ask_llm()` (Gemini) and `load_corpus()` (splits the corpus into documents) | – |

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 4 / 13,428
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. Level 1 has no LLM – same calculation every 6 hours.
2. Numbers (severity, cost, likely parts) are calculated in Python; the LLM only explains and cites.
3. Missing values are flagged, never treated as normal.
4. No leakage – component, cost, severity, downtime, status are never model inputs.
5. Manuals are filtered by machine family before search – the 5 family guides have identical text.
