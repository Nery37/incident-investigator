---
id: SVC-user-service
type: service
service: user-service
team: identity
---

# user-service

Customer profiles and preferences.

- **Owner team:** Identity (`identity`)
- **Tier:** high
- **Kind:** api (Python)
- **Depends on:** `user-db`, `kyc-service`, `event-bus`
- **Called by:** `api-gateway`
- **On-call channel:** #oncall-identity
