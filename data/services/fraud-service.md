---
id: SVC-fraud-service
type: service
service: fraud-service
team: risk
---

# fraud-service

Scores each payment; approve, review or decline.

- **Owner team:** Risk & Fraud (`risk`)
- **Tier:** critical
- **Kind:** api (Python)
- **Depends on:** `fraud-model`, `feature-store`, `session-cache`
- **Called by:** `checkout-service`
- **On-call channel:** #oncall-risk
