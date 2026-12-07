---
id: SVC-secrets-vault
type: service
service: secrets-vault
team: platform
---

# secrets-vault

Stores certificates, API keys and DB passwords.

- **Owner team:** Platform & SRE (`platform`)
- **Tier:** critical
- **Kind:** api (Go)
- **Called by:** `auth-service`, `payment-gateway`, `payments-service`, `payouts-service`
- **On-call channel:** #oncall-platform
