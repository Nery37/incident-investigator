"""Root-cause taxonomy and the incident sampler.

Every incident fact (cause, origin service, blast radius, dates) is drawn here, in code, with a fixed seed.
The LLM only writes prose around these facts, so each document has an exact answer key.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

from investigator.datagen.company import BY_NAME, SERVICES, Service, dependency_graph, dependents


@dataclass(frozen=True)
class RootCause:
    key: str
    title: str
    symptoms: str        # what on-call sees first
    log_hint: str        # a typical log line (the LLM varies it)
    fix: str


def _has(dep_kind: str):
    return lambda s: any(BY_NAME[d].kind == dep_kind for d in s.depends_on)


ROOT_CAUSES: dict[str, tuple[RootCause, callable]] = {
    c.key: (c, pred) for c, pred in [
        (RootCause("connection_pool_exhaustion", "Database connection pool exhaustion",
                   "latency climbs, then requests time out waiting for a DB connection",
                   "HikariPool-1 - Connection is not available, request timed out after 30000ms",
                   "raise the pool size carefully, fix the slow query holding connections, add pool saturation alerts"),
         lambda s: s.kind in ("api", "worker") and _has("database")(s)),
        (RootCause("expired_tls_certificate", "Expired TLS certificate",
                   "sudden spike of handshake failures to or from one service",
                   "x509: certificate has expired or is not yet valid",
                   "renew the certificate, automate renewal, alert 30 days before expiry"),
         lambda s: s.name in ("api-gateway", "payment-gateway", "webhook-dispatcher", "payouts-service")),
        (RootCause("bad_config_deploy", "Bad configuration in a deploy",
                   "error rate jumps right after a deploy",
                   "ConfigError: required key 'upstream.timeout_ms' has invalid value",
                   "roll back, validate config in CI, canary deploys"),
         lambda s: s.kind in ("api", "worker")),
        (RootCause("dns_resolution_failure", "DNS resolution failure",
                   "intermittent 'host not found' errors calling a dependency",
                   "dial tcp: lookup payments-db.internal: no such host",
                   "fix the DNS record / resolver, add DNS caching, alert on resolution errors"),
         lambda s: s.kind in ("api", "worker", "job") and bool(s.depends_on)),
        (RootCause("kafka_consumer_lag", "Kafka consumer lag",
                   "events processed minutes or hours late; nothing is down",
                   "consumer group lag=1843210 on topic payments.events partition 7",
                   "scale consumers, fix the slow handler, alert on lag per partition"),
         lambda s: s.kind == "worker" and "event-bus" in s.depends_on),
        (RootCause("disk_full", "Disk full",
                   "writes fail on a data store while reads still work",
                   "ERROR: could not extend file: No space left on device",
                   "free space / expand the volume, add retention, alert at 80% usage"),
         lambda s: s.kind in ("database", "queue")),
        (RootCause("memory_leak_oom", "Memory leak and OOM kills",
                   "pods restart every few hours with OOMKilled",
                   "Container killed: OOMKilled (exit code 137)",
                   "fix the leak, set memory limits with headroom, alert on restart count"),
         lambda s: s.kind in ("api", "worker") and s.language in ("Java", "Node.js", "Python", "Kotlin")),
        (RootCause("third_party_outage", "Third-party provider outage",
                   "calls to an external provider fail with 5xx while internal services are healthy",
                   "upstream returned 503 Service Unavailable",
                   "fail over or degrade gracefully, circuit breaker, status-page subscription"),
         lambda s: s.kind == "external"),
        (RootCause("provider_rate_limit", "Rate limited by a provider",
                   "a fraction of calls to a provider fail with HTTP 429",
                   "HTTP 429 Too Many Requests (retry-after: 30)",
                   "client-side rate limiting, backoff with jitter, ask the provider for a higher quota"),
         lambda s: s.kind in ("api", "worker") and _has("external")(s)),
        (RootCause("lock_contention_migration", "Lock contention from a schema migration",
                   "queries on one table hang after a migration starts",
                   "LOG: process 4127 still waiting for AccessExclusiveLock on relation payments",
                   "run migrations online (no long exclusive locks), lock_timeout, migrate off-peak"),
         lambda s: s.kind == "database" and s.language in ("PostgreSQL", "MySQL")),
        (RootCause("cache_stampede", "Cache stampede after eviction",
                   "a cache restart or mass eviction sends all traffic to the database at once",
                   "redis: connection refused; cache miss ratio 0.97",
                   "request coalescing, staggered TTLs, warm the cache before taking traffic"),
         lambda s: s.kind == "cache"),
        (RootCause("feature_flag_misconfig", "Feature flag misconfiguration",
                   "a feature meant for 1% of traffic reaches everyone",
                   "flag 'new-installments-engine' evaluated true for 100% of requests",
                   "flag change review, gradual rollout with automatic rollback"),
         lambda s: s.name in ("feature-flags", "checkout-service", "pricing-service")),
        (RootCause("clock_skew", "Clock skew between hosts",
                   "tokens or signatures rejected as 'not yet valid' on some hosts only",
                   "JWT validation failed: token used before issued (iat in the future)",
                   "fix NTP, allow small leeway in token validation, alert on clock drift"),
         lambda s: s.name in ("auth-service", "ledger-service", "payment-gateway")),
        (RootCause("retry_storm", "Retry storm",
                   "a small blip becomes a full outage because clients retry aggressively",
                   "retrying request (attempt 9/10) after 0ms",
                   "exponential backoff with jitter, retry budgets, circuit breakers"),
         lambda s: s.kind in ("api", "worker") and len(s.depends_on) >= 2),
        (RootCause("expired_secret", "Rotated secret not reloaded",
                   "authentication failures after a credential rotation",
                   "FATAL: password authentication failed for user \"svc_payments\"",
                   "reload secrets without restart, rotate with overlap, alert on auth failures"),
         lambda s: "secrets-vault" in s.depends_on),
        (RootCause("cron_overlap", "Overlapping scheduled job runs",
                   "a job runs twice at the same time; duplicated work or deadlocks",
                   "job ledger-reconciler started while previous run (id 88213) still active",
                   "distributed lock per job, idempotent processing, alert on run duration"),
         lambda s: s.kind == "job"),
    ]
}


@dataclass(frozen=True)
class IncidentFacts:
    id: str
    date: str
    duration_min: int
    severity: str
    cause: str
    origin: str
    team: str
    affected: list[str]
    detected_by: str

    def as_dict(self) -> dict:
        return asdict(self)


DETECTION = ["alert on error rate", "alert on latency SLO", "merchant complaint", "synthetic check",
             "on-call engineer noticed a dashboard", "support ticket spike"]


def _severity(origin: Service, affected: list[str]) -> str:
    critical = sum(BY_NAME[a].tier == "critical" for a in affected + [origin.name])
    return "SEV1" if critical >= 3 else "SEV2" if critical >= 1 else "SEV3"


# How often each cause happens, roughly like real incident reviews: bad deploys and vendors dominate.
WEIGHTS = {"bad_config_deploy": 6, "third_party_outage": 5, "connection_pool_exhaustion": 4,
           "kafka_consumer_lag": 3, "retry_storm": 3, "provider_rate_limit": 2, "memory_leak_oom": 2,
           "expired_tls_certificate": 2}


def sample_incidents(n: int, seed: int, prefix: str = "PM", year: int = 2025) -> list[IncidentFacts]:
    """`n` incidents spread over the year: every root cause at least once, the rest drawn by WEIGHTS."""
    rng = random.Random(seed)
    g = dependency_graph()
    keys = list(ROOT_CAUSES)
    rng.shuffle(keys)
    rest = rng.choices(list(ROOT_CAUSES), weights=[WEIGHTS.get(k, 1) for k in ROOT_CAUSES], k=max(0, n - len(keys)))
    order = keys[:n] + rest
    rng.shuffle(order)
    out: list[IncidentFacts] = []
    start = datetime(year, 1, 6)
    for i in range(n):
        cause, eligible = ROOT_CAUSES[order[i]]
        origin = rng.choice([s for s in SERVICES if eligible(s)])
        affected = dependents(origin.name, depth=2, g=g)
        day = start + timedelta(days=int(i * 350 / n) + rng.randint(0, 3), hours=rng.randint(0, 23),
                                minutes=rng.choice([0, 7, 15, 22, 38, 45, 51]))
        out.append(IncidentFacts(
            id=f"{prefix}-{year}-{i + 1:03d}", date=day.strftime("%Y-%m-%d %H:%M"),
            duration_min=rng.choice([12, 18, 25, 34, 47, 63, 85, 120, 190]),
            severity=_severity(origin, affected), cause=cause.key, origin=origin.name,
            team=origin.team, affected=affected, detected_by=rng.choice(DETECTION)))
    return out
