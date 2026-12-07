---
id: SVC-auth-service
type: service
service: auth-service
team: identity
---

# auth-service

Issues and validates OAuth tokens for merchants and customers.

- **Owner team:** Identity (`identity`)
- **Tier:** critical
- **Kind:** api (Go)
- **Depends on:** `user-db`, `session-cache`, `secrets-vault`
- **Called by:** `api-gateway`
- **On-call channel:** #oncall-identity
