---
id: SVC-payments-service
type: service
service: payments-service
team: core-payments
---

# payments-service

Authorizes and captures payments; source of truth for payment status.

- **Owner team:** Payments Core (`core-payments`)
- **Tier:** critical
- **Kind:** api (Java)
- **Depends on:** `payments-db`, `payment-gateway`, `ledger-service`, `event-bus`, `secrets-vault`
- **Called by:** `chargeback-service`, `checkout-service`, `refunds-service`
- **On-call channel:** #oncall-core-payments
