---
id: SVC-kyc-service
type: service
service: kyc-service
team: identity
---

# kyc-service

Know-your-customer checks with an external identity provider.

- **Owner team:** Identity (`identity`)
- **Tier:** high
- **Kind:** api (Python)
- **Depends on:** `kyc-provider`, `user-db`, `document-store`
- **Called by:** `user-service`
- **On-call channel:** #oncall-identity
