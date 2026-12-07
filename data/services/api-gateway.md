---
id: SVC-api-gateway
type: service
service: api-gateway
team: platform
---

# api-gateway

Public entry point; TLS termination, routing and request authentication.

- **Owner team:** Platform & SRE (`platform`)
- **Tier:** critical
- **Kind:** api (Go)
- **Depends on:** `auth-service`, `rate-limiter`, `checkout-service`, `merchant-service`, `user-service`
- **Called by:** `merchant-dashboard`
- **On-call channel:** #oncall-platform
