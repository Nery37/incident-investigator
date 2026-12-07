---
id: SVC-payouts-service
type: service
service: payouts-service
team: money-movement
---

# payouts-service

Sends money to merchants' bank accounts.

- **Owner team:** Money Movement (`money-movement`)
- **Tier:** high
- **Kind:** worker (Kotlin)
- **Depends on:** `payouts-db`, `bank-api`, `secrets-vault`
- **Called by:** `settlement-service`
- **On-call channel:** #oncall-money-movement
