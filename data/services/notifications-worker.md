---
id: SVC-notifications-worker
type: service
service: notifications-worker
team: comms
---

# notifications-worker

Retries failed notifications; not the same thing as notification-service.

- **Owner team:** Communications (`comms`)
- **Tier:** medium
- **Kind:** worker (Node.js)
- **Depends on:** `event-bus`, `webhook-dispatcher`
- **On-call channel:** #oncall-comms
