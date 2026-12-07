---
id: SVC-event-bus
type: service
service: event-bus
team: platform
---

# event-bus

queue used by Pagare.

- **Owner team:** Platform & SRE (`platform`)
- **Tier:** critical
- **Kind:** queue (Kafka)
- **Called by:** `chargeback-service`, `ledger-service`, `merchant-service`, `notification-service`, `notifications-worker`, `payments-service`, `refunds-service`, `settlement-service`, `user-service`, `webhook-dispatcher`
- **On-call channel:** #oncall-platform
