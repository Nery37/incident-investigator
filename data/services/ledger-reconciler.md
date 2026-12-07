---
id: SVC-ledger-reconciler
type: service
service: ledger-reconciler
team: money-movement
---

# ledger-reconciler

Nightly reconciliation between the ledger, payments and bank statements.

- **Owner team:** Money Movement (`money-movement`)
- **Tier:** high
- **Kind:** job (Python)
- **Depends on:** `ledger-db`, `payments-db`, `bank-statement-sftp`
- **On-call channel:** #oncall-money-movement
