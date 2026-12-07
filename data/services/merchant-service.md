---
id: SVC-merchant-service
type: service
service: merchant-service
team: merchant
---

# merchant-service

Merchant accounts, API keys and settings.

- **Owner team:** Merchant Experience (`merchant`)
- **Tier:** high
- **Kind:** api (Python)
- **Depends on:** `merchant-db`, `search-service`, `event-bus`
- **Called by:** `api-gateway`, `webhook-dispatcher`
- **On-call channel:** #oncall-merchant
