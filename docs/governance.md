# Governance Note

OS-TACM demonstrates trustworthy AI controls for crop-management decision support.

## Governance Questions

Each high-impact recommendation should answer:

1. What data were used?
2. Which model version generated the result?
3. Why was the action recommended?
4. What uncertainty or limitation was reported?
5. What happened after the farmer acted or overrode the recommendation?

## Actor Responsibilities

| Actor | Responsibility |
|---|---|
| Farmer / farm manager | Review, approve, revise, or override recommendations |
| Agronomist / extension officer | Validate agronomic logic and support adoption |
| Data/AI team | Maintain data quality, model training, model registry, and drift checks |
| Auditor / governance reviewer | Review evidence trail, model cards, decision logs, and outcomes |

## Disclaimer

This project uses synthetic data. It is not suitable for production crop-management decisions without real-world validation, agronomic review, cybersecurity hardening, and governance approval.
