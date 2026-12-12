# Intelligent Factory – Level 1: Identification

Finds which of the 80 machines is in trouble and how soon. Plain Python, no agents, no LLM.

## Run

```
pip install -r requirements.txt
run_all.bat          (Windows)
sh run_all.sh        (Mac / Linux)
```
Always run from this folder. Takes about 15 seconds.

## Files (read in this order)

| File | Model | What it does | Output |
|---|---|---|---|
| `src/step1_data_quality.py` | Rules | missing values, duplicates, conflicting readings, gaps, impossible values, stuck sensor, overload, missing technician → trust score | `outputs/step1_clean.csv` |
| `src/step2_features.py` | – | connects CSV 1 + CSV 2: z-scores vs each machine's normal, 1-day / 3-day averages, slope, days since maintenance, label `fail_72h` | `outputs/step2_features.csv` |
| `src/step3_anomaly.py` | Isolation Forest | current–load mismatch, high vibration at low load, unknown anomaly (incl. CNC) | `outputs/step3_anomaly.csv` |
| `src/step4_failure_risk.py` | LightGBM | chance of failure within 72 h + honest test | `outputs/step4_risk.csv` |
| `src/step5_trend.py` | ARIMA | function: hours until vibration crosses the danger level (used by step 6) | – |
| `src/step6_identify.py` | all | checks every machine at one moment → GREEN / AMBER / RED | `outputs/alert_cards.json` |

## Results (test months 25 Aug – 8 Oct)

- Failures caught 35 / 35 · false alarms 5 / 13,428 · PR-AUC 0.98 · simple vibration rule also 35 / 35
- Check at 8 Sep 12:00 → M-079, M-030 (RED), M-073, M-067 (AMBER): all 4 failed within 4.3 days

## Design decisions

1. No agents in Level 1 – same calculation every 6 hours, nothing to decide.
2. Missing values are flagged, never filled as "normal".
3. No leakage – component, cost, severity, downtime, status are never model inputs.
4. `days_since_maintenance` is the top clue – may be a pattern of the synthetic data; check in review.
