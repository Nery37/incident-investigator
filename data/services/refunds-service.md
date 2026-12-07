---
id: SVC-refunds-service
type: service
service: refunds-service
team: core-payments
---

# refunds-service

Processes refunds and partial refunds.

- **Owner team:** Payments Core (`core-payments`)
- **Tier:** high
- **Kind:** worker (Java)
- **Depends on:** `payments-service`, `ledger-service`, `event-bus`
- **On-call channel:** #oncall-core-payments
