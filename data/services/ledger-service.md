---
id: SVC-ledger-service
type: service
service: ledger-service
team: money-movement
---

# ledger-service

Double-entry ledger; every money movement is recorded here.

- **Owner team:** Money Movement (`money-movement`)
- **Tier:** critical
- **Kind:** api (Kotlin)
- **Depends on:** `ledger-db`, `event-bus`
- **Called by:** `payments-service`, `refunds-service`, `settlement-service`
- **On-call channel:** #oncall-money-movement
