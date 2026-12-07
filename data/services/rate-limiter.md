---
id: SVC-rate-limiter
type: service
service: rate-limiter
team: platform
---

# rate-limiter

Token-bucket limits per merchant and per IP.

- **Owner team:** Platform & SRE (`platform`)
- **Tier:** critical
- **Kind:** api (Go)
- **Depends on:** `session-cache`
- **Called by:** `api-gateway`
- **On-call channel:** #oncall-platform
