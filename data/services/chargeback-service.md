---
id: SVC-chargeback-service
type: service
service: chargeback-service
team: risk
---

# chargeback-service

Handles disputes opened by card holders.

- **Owner team:** Risk & Fraud (`risk`)
- **Tier:** medium
- **Kind:** worker (Python)
- **Depends on:** `payments-service`, `card-network`, `event-bus`
- **On-call channel:** #oncall-risk
