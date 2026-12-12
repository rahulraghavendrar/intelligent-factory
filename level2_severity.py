import json
import pandas as pd
from tools import ask_llm, load_corpus

SYMPTOMS = {"vibration": "vibration increase", "temperature": "temperature increase",
            "motor": "motor current increase", "rpm": "speed drop", "anomaly": "unusual behaviour"}

cards = json.load(open("outputs/alert_cards.json"))
events = pd.read_csv("data/02_maintenance_and_incidents.csv", parse_dates=["event_timestamp"])
machine_types = pd.read_csv("data/01_machine_sensor_history.csv")[["machine_id", "machine_type"]].drop_duplicates()
events = events.merge(machine_types, on="machine_id")
field_notes = [d for d in load_corpus() if d["id"].startswith("FIELD-NOTE")]

severity_cards = []
for card in cards:
    now = pd.Timestamp(card["time"])
    past = events[events["event_timestamp"] < now]
    history = past[(past["machine_id"] == card["machine_id"]) & (past["event_timestamp"] > now - pd.Timedelta(days=90))]
    type_failures = past[(past["machine_type"] == card["machine_type"]) & (past["record_type"] == "Failure")]
    notes = [n for n in field_notes if n["machine"] == card["machine_id"] and n["date"] < str(now.date())]

    likely_parts = (type_failures["component"].value_counts(normalize=True).head(3) * 100).round().to_dict()
    cost_if_fails = round(type_failures["recorded_cost_inr"].mean())
    downtime_if_fails = round(type_failures["downtime_hours"].mean(), 1)
    symptoms = sorted({SYMPTOMS[r.split("_")[0]] for r in card["top_reasons"] if r.split("_")[0] in SYMPTOMS})

    danger = card["hours_until_danger"]
    if card["risk_72h"] >= 0.7 or (danger is not None and danger <= 24):
        urgency = 3
    elif card["risk_72h"] >= 0.3 or card["anomaly"] or danger is not None:
        urgency = 2
    else:
        urgency = 1
    impact = {"High": 3, "Medium": 2, "Low": 1}[card["criticality"]]
    score = urgency + impact
    level = "CRITICAL" if score >= 5 else "HIGH" if score == 4 else "MEDIUM" if score == 3 else "LOW"

    history_text = "\n".join(
        f"{r.record_id} | {r.event_timestamp.date()} | {r.record_type} | {r.component} | {r.technician_observation} | {r.status}"
        for r in history.itertuples())
    notes_text = "\n".join(f"{n['id']} | {n['date']} | {n['text']}" for n in notes)

    prompt = f"""You are a maintenance reliability engineer.
Machine {card['machine_id']} ({card['machine_type']}, {card['plant']}) has a {card['risk_72h']:.0%} chance of failing within 72 hours.
Sensor symptoms: {', '.join(symptoms)}. Sensor trust score: {card['trust_score']}.
Calculated severity: {level}. If it fails: about Rs {cost_if_fails} and {downtime_if_fails} hours of downtime.
Parts that usually fail on this machine type (%): {likely_parts}

Maintenance history (last 90 days):
{history_text or 'none'}

Field notes (unverified):
{notes_text or 'none'}

In at most 5 short bullets:
1. Does the evidence support the alarm?
2. Which notes conflict with the sensors, and how much should we trust them?
3. Which part is most likely failing, and why?
Cite record IDs. Do not invent numbers."""

    severity_cards.append({
        "machine_id": card["machine_id"],
        "machine_type": card["machine_type"],
        "time": card["time"],
        "severity": level,
        "risk_72h": card["risk_72h"],
        "symptoms": symptoms,
        "likely_parts": likely_parts,
        "cost_if_fails": cost_if_fails,
        "downtime_if_fails": downtime_if_fails,
        "evidence": history["record_id"].tolist() + [n["id"] for n in notes],
        "explanation": ask_llm(prompt),
    })
    print(card["machine_id"], level, likely_parts, "evidence:", severity_cards[-1]["evidence"])

json.dump(severity_cards, open("outputs/severity_cards.json", "w"), indent=2)
