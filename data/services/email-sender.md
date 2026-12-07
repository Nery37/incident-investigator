---
id: SVC-email-sender
type: service
service: email-sender
team: comms
---

# email-sender

Sends e-mails.

- **Owner team:** Communications (`comms`)
- **Tier:** medium
- **Kind:** worker (Node.js)
- **Depends on:** `email-provider`
- **Called by:** `notification-service`
- **On-call channel:** #oncall-comms
