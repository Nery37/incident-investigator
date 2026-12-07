---
id: SVC-payment-gateway
type: service
service: payment-gateway
team: core-payments
---

# payment-gateway

Adapter to the card networks and to PIX (instant payments).

- **Owner team:** Payments Core (`core-payments`)
- **Tier:** critical
- **Kind:** api (Go)
- **Depends on:** `card-network`, `pix-spi`, `secrets-vault`
- **Called by:** `payments-service`
- **On-call channel:** #oncall-core-payments
