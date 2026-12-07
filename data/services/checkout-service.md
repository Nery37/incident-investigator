---
id: SVC-checkout-service
type: service
service: checkout-service
team: core-payments
---

# checkout-service

Builds the payment intent and orchestrates the purchase.

- **Owner team:** Payments Core (`core-payments`)
- **Tier:** critical
- **Kind:** api (Java)
- **Depends on:** `payments-service`, `pricing-service`, `fraud-service`, `session-cache`, `feature-flags`
- **Called by:** `api-gateway`
- **On-call channel:** #oncall-core-payments
