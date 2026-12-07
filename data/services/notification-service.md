---
id: SVC-notification-service
type: service
service: notification-service
team: comms
---

# notification-service

Decides which notification to send for each event.

- **Owner team:** Communications (`comms`)
- **Tier:** medium
- **Kind:** worker (Node.js)
- **Depends on:** `event-bus`, `email-sender`, `sms-sender`
- **On-call channel:** #oncall-comms
