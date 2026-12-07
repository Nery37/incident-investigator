---
id: SVC-sms-sender
type: service
service: sms-sender
team: comms
---

# sms-sender

Sends SMS.

- **Owner team:** Communications (`comms`)
- **Tier:** medium
- **Kind:** worker (Node.js)
- **Depends on:** `sms-provider`
- **Called by:** `notification-service`
- **On-call channel:** #oncall-comms
