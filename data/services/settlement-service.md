---
id: SVC-settlement-service
type: service
service: settlement-service
team: money-movement
---

# settlement-service

Computes what each merchant is owed (D+1 / D+30).

- **Owner team:** Money Movement (`money-movement`)
- **Tier:** high
- **Kind:** worker (Kotlin)
- **Depends on:** `ledger-service`, `payouts-service`, `event-bus`
- **On-call channel:** #oncall-money-movement
