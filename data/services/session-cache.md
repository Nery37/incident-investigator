---
id: SVC-session-cache
type: service
service: session-cache
team: platform
---

# session-cache

cache used by Pagare.

- **Owner team:** Platform & SRE (`platform`)
- **Tier:** critical
- **Kind:** cache (Redis)
- **Called by:** `auth-service`, `checkout-service`, `currency-service`, `feature-flags`, `fraud-service`, `rate-limiter`
- **On-call channel:** #oncall-platform
