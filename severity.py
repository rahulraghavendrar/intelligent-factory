import json
from collections import Counter
import pandas as pd
from rag import search, ask_llm

LEVELS = {2: "LOW", 3: "MEDIUM", 4: "HIGH", 5: "CRITICAL", 6: "CRITICAL"}

cards = []
for alert in json.load(open("outputs/alert_cards.json")):
    now = pd.Timestamp(alert["time"]).timestamp()
    symptoms = sorted(set(reason.split("_")[0] for reason in alert["top_reasons"]))

    history = search(alert["machine_type"], k=20, before=now, machine_id=[alert["machine_id"]])
    failures = search(alert["machine_type"], k=50, before=now, family=[alert["machine_type"]], record_type=["Failure"])

    likely_parts = dict(Counter(d.metadata["component"] for d in failures).most_common(3))
    cost = round(sum(d.metadata["cost"] for d in failures) / max(len(failures), 1))

    urgency = 3 if alert["risk_72h"] >= 0.7 else 2 if alert["risk_72h"] >= 0.3 or alert["anomaly"] else 1
    impact = {"High": 3, "Medium": 2, "Low": 1}[alert["criticality"]]
    severity = LEVELS[urgency + impact]

    evidence = "\n".join(d.page_content for d in history)
    explanation = ask_llm(f"Machine {alert['machine_id']} has a {alert['risk_72h']:.0%} failure risk in 72 h "
                          f"({', '.join(symptoms)}). Severity {severity}. Using ONLY these records, say whether they "
                          f"support the alarm, which notes conflict, and which part is likely failing. Cite IDs.\n\n{evidence}")

    cards.append({"machine_id": alert["machine_id"], "machine_type": alert["machine_type"], "severity": severity,
                  "symptoms": symptoms, "likely_parts": likely_parts, "cost_if_fails": cost,
                  "evidence": [d.metadata["doc_id"] for d in history], "explanation": explanation})
    print(alert["machine_id"], severity, likely_parts, "Rs", cost, cards[-1]["evidence"])

json.dump(cards, open("outputs/severity_cards.json", "w"), indent=2)
