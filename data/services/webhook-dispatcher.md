---
id: SVC-webhook-dispatcher
type: service
service: webhook-dispatcher
team: comms
---

# webhook-dispatcher

Delivers webhooks to merchants' servers with retries.

- **Owner team:** Communications (`comms`)
- **Tier:** high
- **Kind:** worker (Go)
- **Depends on:** `event-bus`, `merchant-service`
- **Called by:** `notifications-worker`
- **On-call channel:** #oncall-comms
