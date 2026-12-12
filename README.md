# Intelligent Factory – predictive maintenance

## Run

```
pip install -r requirements.txt
copy .env.example .env      (paste your Gemini key from aistudio.google.com)
run_all.bat                 (Mac / Linux: sh run_all.sh)
```
No Docker needed – Qdrant stores its data in the local `qdrant_db` folder.
The first run of `ingest.py` downloads the embedding model `all-MiniLM-L6-v2` (about 90 MB).
Without a Gemini key everything still runs; only the written answers are skipped.

## Files (run in this order)

| File | What it does | Output |
|---|---|---|
| `step1_load.py` | Finds and loads both CSVs, prints shapes, columns, first rows | – |
| `step2_clean.py` | Converts dates, removes duplicates, reports missing values | `data/processed/clean_*.csv` |
| `step3_missing.py` | Fills missing temperature / vibration with each machine's median, missing technician with "Unknown" | `data/processed/clean_*.csv` |
| `step4_integrate.py` | Connects CSV 1 + CSV 2 with merge_asof → hours to next failure, label `failure_within_24h` | `data/processed/integrated_sensor_failure_data.csv` |
| `step5_eda.py` | Statistics and 4 charts | `outputs/plots/*.png` |
| `ingest.py` | Maintenance records (before "now") + manuals → RecursiveCharacterTextSplitter → HuggingFace embeddings → Qdrant | `qdrant_db/` |
| `rag.py` | Finds machines whose vibration is more than 2 spreads above normal at "now" → searches Qdrant for their records + manuals → Gemini explains | `outputs/rag_answers.json` |

## Result at 8 Sep 12:00

M-079 (HIGH), M-030, M-073, M-067 (MEDIUM) are flagged – all four really failed within 4.3 days.
