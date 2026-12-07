"""The fictional company "Pagare" (a fintech): services, teams and who calls whom.

This file is the ground truth. The knowledge graph extracted later by an LLM is scored against it, and
incident blast radius is computed from it, so answers to multi-hop questions are known exactly.
Similar names on purpose (payments-service / payment-gateway / payouts-service, ledger-service / ledger-db /
ledger-reconciler): that is what makes keyword search and reranking matter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

TEAMS = {
    "core-payments": "Payments Core",
    "money-movement": "Money Movement",
    "risk": "Risk & Fraud",
    "identity": "Identity",
    "merchant": "Merchant Experience",
    "platform": "Platform & SRE",
    "data": "Data Platform",
    "comms": "Communications",
}


@dataclass(frozen=True)
class Service:
    name: str
    team: str
    tier: str                      # critical | high | medium
    kind: str                      # api | worker | job | database | cache | queue | external
    language: str = ""
    depends_on: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""


SERVICES: list[Service] = [
    # edge
    Service("api-gateway", "platform", "critical", "api", "Go",
            ("auth-service", "rate-limiter", "checkout-service", "merchant-service", "user-service"),
            "Public entry point; TLS termination, routing and request authentication."),
    Service("rate-limiter", "platform", "critical", "api", "Go", ("session-cache",),
            "Token-bucket limits per merchant and per IP."),
    Service("auth-service", "identity", "critical", "api", "Go", ("user-db", "session-cache", "secrets-vault"),
            "Issues and validates OAuth tokens for merchants and customers."),
    Service("user-service", "identity", "high", "api", "Python", ("user-db", "kyc-service", "event-bus"),
            "Customer profiles and preferences."),
    Service("kyc-service", "identity", "high", "api", "Python", ("kyc-provider", "user-db", "document-store"),
            "Know-your-customer checks with an external identity provider."),
    # payments
    Service("checkout-service", "core-payments", "critical", "api", "Java",
            ("payments-service", "pricing-service", "fraud-service", "session-cache", "feature-flags"),
            "Builds the payment intent and orchestrates the purchase."),
    Service("payments-service", "core-payments", "critical", "api", "Java",
            ("payments-db", "payment-gateway", "ledger-service", "event-bus", "secrets-vault"),
            "Authorizes and captures payments; source of truth for payment status."),
    Service("payment-gateway", "core-payments", "critical", "api", "Go", ("card-network", "pix-spi", "secrets-vault"),
            "Adapter to the card networks and to PIX (instant payments)."),
    Service("pricing-service", "core-payments", "high", "api", "Kotlin", ("pricing-db", "currency-service"),
            "Fees, discounts and installment interest."),
    Service("currency-service", "core-payments", "medium", "api", "Python", ("fx-provider", "session-cache"),
            "FX rates for cross-border payments."),
    Service("refunds-service", "core-payments", "high", "worker", "Java", ("payments-service", "ledger-service", "event-bus"),
            "Processes refunds and partial refunds."),
    # money movement
    Service("ledger-service", "money-movement", "critical", "api", "Kotlin", ("ledger-db", "event-bus"),
            "Double-entry ledger; every money movement is recorded here."),
    Service("ledger-reconciler", "money-movement", "high", "job", "Python", ("ledger-db", "payments-db", "bank-statement-sftp"),
            "Nightly reconciliation between the ledger, payments and bank statements."),
    Service("settlement-service", "money-movement", "high", "worker", "Kotlin", ("ledger-service", "payouts-service", "event-bus"),
            "Computes what each merchant is owed (D+1 / D+30)."),
    Service("payouts-service", "money-movement", "high", "worker", "Kotlin", ("payouts-db", "bank-api", "secrets-vault"),
            "Sends money to merchants' bank accounts."),
    # risk
    Service("fraud-service", "risk", "critical", "api", "Python", ("fraud-model", "feature-store", "session-cache"),
            "Scores each payment; approve, review or decline."),
    Service("fraud-model", "risk", "high", "api", "Python", ("feature-store",),
            "Model server for the fraud classifier."),
    Service("chargeback-service", "risk", "medium", "worker", "Python", ("payments-service", "card-network", "event-bus"),
            "Handles disputes opened by card holders."),
    # merchant
    Service("merchant-service", "merchant", "high", "api", "Python", ("merchant-db", "search-service", "event-bus"),
            "Merchant accounts, API keys and settings."),
    Service("merchant-dashboard", "merchant", "medium", "api", "TypeScript", ("api-gateway", "reporting-service"),
            "Web dashboard for merchants."),
    Service("reporting-service", "data", "medium", "api", "Python", ("analytics-warehouse", "search-service"),
            "Sales reports and exports for merchants."),
    Service("search-service", "merchant", "medium", "api", "Java", ("search-cluster",),
            "Search over transactions and merchants (Elasticsearch)."),
    # comms
    Service("notification-service", "comms", "medium", "worker", "Node.js", ("event-bus", "email-sender", "sms-sender"),
            "Decides which notification to send for each event."),
    Service("notifications-worker", "comms", "medium", "worker", "Node.js", ("event-bus", "webhook-dispatcher"),
            "Retries failed notifications; not the same thing as notification-service."),
    Service("webhook-dispatcher", "comms", "high", "worker", "Go", ("event-bus", "merchant-service"),
            "Delivers webhooks to merchants' servers with retries."),
    Service("email-sender", "comms", "medium", "worker", "Node.js", ("email-provider",), "Sends e-mails."),
    Service("sms-sender", "comms", "medium", "worker", "Node.js", ("sms-provider",), "Sends SMS."),
    # platform
    Service("feature-flags", "platform", "high", "api", "Go", ("session-cache",), "Feature flag evaluation."),
    Service("secrets-vault", "platform", "critical", "api", "Go", (), "Stores certificates, API keys and DB passwords."),
    # data stores
    Service("payments-db", "core-payments", "critical", "database", "PostgreSQL"),
    Service("ledger-db", "money-movement", "critical", "database", "PostgreSQL"),
    Service("user-db", "identity", "critical", "database", "PostgreSQL"),
    Service("merchant-db", "merchant", "high", "database", "PostgreSQL"),
    Service("pricing-db", "core-payments", "high", "database", "MySQL"),
    Service("payouts-db", "money-movement", "high", "database", "PostgreSQL"),
    Service("session-cache", "platform", "critical", "cache", "Redis"),
    Service("feature-store", "risk", "high", "cache", "Redis"),
    Service("event-bus", "platform", "critical", "queue", "Kafka"),
    Service("search-cluster", "merchant", "medium", "database", "Elasticsearch"),
    Service("analytics-warehouse", "data", "medium", "database", "BigQuery"),
    Service("document-store", "identity", "medium", "database", "S3"),
    # third parties
    Service("card-network", "core-payments", "critical", "external", description="Card schemes (Visa/Mastercard) acquirer."),
    Service("pix-spi", "core-payments", "critical", "external", description="Central bank instant-payment network (PIX)."),
    Service("bank-api", "money-movement", "high", "external", description="Partner bank used for payouts."),
    Service("bank-statement-sftp", "money-movement", "medium", "external", description="Daily bank statement files."),
    Service("kyc-provider", "identity", "high", "external", description="Identity verification vendor."),
    Service("fx-provider", "core-payments", "medium", "external", description="Exchange-rate vendor."),
    Service("email-provider", "comms", "medium", "external", description="Transactional e-mail vendor."),
    Service("sms-provider", "comms", "medium", "external", description="SMS vendor."),
]

BY_NAME = {s.name: s for s in SERVICES}


def dependency_graph() -> nx.DiGraph:
    """Edge A -> B means "A calls / depends on B"."""
    g = nx.DiGraph()
    for s in SERVICES:
        g.add_node(s.name, team=s.team, tier=s.tier, kind=s.kind)
        for d in s.depends_on:
            assert d in BY_NAME, f"{s.name} depends on unknown {d}"
            g.add_edge(s.name, d)
    return g


def dependents(service: str, depth: int = 2, g: nx.DiGraph | None = None) -> list[str]:
    """Who is hurt when `service` fails: callers, then callers of callers (up to `depth` hops)."""
    g = g or dependency_graph()
    seen, frontier = set(), {service}
    for _ in range(depth):
        frontier = {p for n in frontier for p in g.predecessors(n)} - seen - {service}
        seen |= frontier
    return sorted(seen)
