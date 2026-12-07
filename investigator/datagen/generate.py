"""Writes the Pagare knowledge base: service pages (from code), postmortems, runbooks and ADRs (LLM prose).

    python -m investigator.datagen.generate            # everything missing (idempotent: skips existing files)

Every document starts with YAML front matter holding the facts that were drawn in code (the answer key).
The retriever indexes the body only; evals read the front matter.
"""
from __future__ import annotations

import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import typer
import yaml
from langchain_core.messages import HumanMessage, SystemMessage

from investigator.budget import BudgetTracker
from investigator.config import DATA
from investigator.datagen.company import BY_NAME, SERVICES, TEAMS, dependency_graph, dependents
from investigator.datagen.incidents import ROOT_CAUSES, IncidentFacts, sample_incidents
from investigator.llm import chat_model, text

CORPUS_SEED = 7
N_POSTMORTEMS = 60

STYLE = ("You write internal engineering documents for Pagare, a Brazilian fintech. Plain, specific, "
         "technical English, like a real SRE team writes. Markdown, no front matter, no preamble. "
         "Never invent services that are not listed in the facts; use the exact service names given.")


def write_doc(path: Path, meta: dict, body: str) -> None:
    """Front matter + body; drops a second H1 the LLM sometimes adds under our own title."""
    body = re.sub(r"^(# [^\n]+\n\n)# [^\n]+\n\n", r"\1", body.strip(), count=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    path.write_text(f"---\n{head}\n---\n\n{body.strip()}\n", encoding="utf-8")


def read_doc(path: Path) -> tuple[dict, str]:
    raw = path.read_text(encoding="utf-8")
    _, head, body = raw.split("---\n", 2)
    return yaml.safe_load(head), body.strip()


# ---------- service pages (no LLM: straight from the ground truth) ----------

def service_pages() -> int:
    g = dependency_graph()
    for s in SERVICES:
        callers = sorted(g.predecessors(s.name))
        lines = [f"# {s.name}", "", s.description or f"{s.kind} used by Pagare.", "",
                 f"- **Owner team:** {TEAMS[s.team]} (`{s.team}`)", f"- **Tier:** {s.tier}",
                 f"- **Kind:** {s.kind}" + (f" ({s.language})" if s.language else "")]
        if s.depends_on:
            lines.append("- **Depends on:** " + ", ".join(f"`{d}`" for d in s.depends_on))
        if callers:
            lines.append("- **Called by:** " + ", ".join(f"`{c}`" for c in callers))
        lines.append(f"- **On-call channel:** #oncall-{s.team}")
        write_doc(DATA / "services" / f"{s.name}.md",
                  {"id": f"SVC-{s.name}", "type": "service", "service": s.name, "team": s.team}, "\n".join(lines))
    return len(SERVICES)


# ---------- postmortems ----------

def postmortem_prompt(f: IncidentFacts) -> list:
    cause, _ = ROOT_CAUSES[f.cause]
    origin = BY_NAME[f.origin]
    facts = (f"Incident {f.id}, {f.date} (UTC-3), lasted {f.duration_min} minutes, {f.severity}.\n"
             f"Root cause category: {cause.title}. It started in `{f.origin}` ({origin.kind}"
             f"{', ' + origin.language if origin.language else ''}), owned by team {TEAMS[f.team]}.\n"
             f"Services that degraded because they depend on it: {', '.join(f.affected) or 'none'}.\n"
             f"Typical first symptom: {cause.symptoms}. Example log line (vary it): {cause.log_hint}\n"
             f"Detected by: {f.detected_by}. Typical fix: {cause.fix}.")
    ask = ("Write the blameless postmortem with sections: Summary, Impact (customer and business, with plausible "
           "numbers), Timeline (5-9 timestamped bullets), Root cause (concrete technical detail, include the log "
           "line), Resolution, What went well / What went wrong, Action items (3-5, each with an owner team). "
           "300-450 words. Mention the affected services by name where it makes sense.")
    return [SystemMessage(STYLE), HumanMessage(f"{facts}\n\n{ask}")]


def postmortems(budget: BudgetTracker, workers: int = 6) -> int:
    facts = [f for f in sample_incidents(N_POSTMORTEMS, seed=CORPUS_SEED)
             if not (DATA / "postmortems" / f"{f.id}.md").exists()]
    llm = chat_model("main", max_tokens=900, temperature=0.7)

    def one(f: IncidentFacts) -> None:
        body = text(llm, postmortem_prompt(f), budget, run_name=f"datagen.postmortem.{f.id}")
        title = f"# {f.id}: {ROOT_CAUSES[f.cause][0].title} in {f.origin}"
        write_doc(DATA / "postmortems" / f"{f.id}.md", {**f.as_dict(), "type": "postmortem"}, f"{title}\n\n{body}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, facts))
    return len(facts)


# ---------- runbooks ----------

def runbook_specs(n: int = 40) -> list[dict]:
    """Runbooks for the (service, cause) pairs that actually happen, plus a few that never did (realistic)."""
    rng = random.Random(CORPUS_SEED + 1)
    pairs: list[tuple[str, str]] = []
    for f in sample_incidents(N_POSTMORTEMS, seed=CORPUS_SEED):
        if (f.origin, f.cause) not in pairs:
            pairs.append((f.origin, f.cause))
    rng.shuffle(pairs)
    pairs = pairs[: n - 6]
    while len(pairs) < n:
        key = rng.choice(list(ROOT_CAUSES))
        cands = [s.name for s in SERVICES if ROOT_CAUSES[key][1](s) and (s.name, key) not in pairs]
        if cands:
            pairs.append((rng.choice(cands), key))
    return [{"id": f"RB-{i + 1:03d}", "service": s, "cause": c} for i, (s, c) in enumerate(pairs)]


def runbook_prompt(spec: dict) -> list:
    cause, _ = ROOT_CAUSES[spec["cause"]]
    s = BY_NAME[spec["service"]]
    facts = (f"Runbook for `{s.name}` ({s.kind}{', ' + s.language if s.language else ''}, tier {s.tier}, team "
             f"{TEAMS[s.team]}, on-call channel #oncall-{s.team}). Failure mode: {cause.title}.\n"
             f"Depends on: {', '.join(s.depends_on) or 'nothing'}. If it fails, these degrade: "
             f"{', '.join(dependents(s.name)) or 'nothing'}.\nSymptoms: {cause.symptoms}. Log: {cause.log_hint}. "
             f"Fix direction: {cause.fix}.")
    ask = ("Write the runbook with sections: When to use, Symptoms and alerts (name 1-2 concrete alerts and "
           "dashboards), Diagnosis (numbered steps with real-looking commands: kubectl, psql, redis-cli, "
           "kafka-consumer-groups, curl, as fits), Mitigation, Escalation (who and when). 250-380 words.")
    return [SystemMessage(STYLE), HumanMessage(f"{facts}\n\n{ask}")]


def runbooks(budget: BudgetTracker, workers: int = 6) -> int:
    specs = [r for r in runbook_specs() if not (DATA / "runbooks" / f"{r['id']}.md").exists()]
    llm = chat_model("main", max_tokens=800, temperature=0.6)

    def one(r: dict) -> None:
        body = text(llm, runbook_prompt(r), budget, run_name=f"datagen.runbook.{r['id']}")
        title = f"# {r['id']}: {r['service']} - {ROOT_CAUSES[r['cause']][0].title}"
        write_doc(DATA / "runbooks" / f"{r['id']}.md", {**r, "type": "runbook"}, f"{title}\n\n{body}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, specs))
    return len(specs)


# ---------- ADRs ----------

ADRS = [
    ("Kafka as the event bus", ["event-bus"], "Chose Kafka over RabbitMQ for replay and ordering per key; payment events keyed by payment_id; 7-day retention."),
    ("Single payment-gateway adapter for cards and PIX", ["payment-gateway", "card-network", "pix-spi"], "One Go service owns all scheme integrations; payments-service never calls card-network or pix-spi directly."),
    ("Double-entry ledger as the money source of truth", ["ledger-service", "ledger-db"], "Every movement is two entries; balances are derived; ledger-db is append-only."),
    ("Session and rate-limit state in Redis", ["session-cache", "rate-limiter", "auth-service"], "One Redis cluster (session-cache) for sessions, rate-limit buckets and feature-flag cache; accepted the shared-fate risk."),
    ("Fraud scoring is synchronous on checkout", ["fraud-service", "checkout-service"], "Checkout waits up to 300 ms for the fraud score; on timeout it approves below R$ 500 and sends the rest to review."),
    ("Secrets and certificates live in secrets-vault", ["secrets-vault"], "No secrets in env files; services fetch at start; certificates renewed by a job 30 days before expiry (added after an incident)."),
    ("Nightly reconciliation instead of real-time", ["ledger-reconciler", "bank-statement-sftp"], "Reconciliation runs at 02:00 from bank statement files; a distributed lock prevents overlapping runs."),
    ("Webhooks with at-least-once delivery", ["webhook-dispatcher"], "Retries with exponential backoff for 24 h; merchants must deduplicate by event id."),
    ("Feature flags with percentage rollout", ["feature-flags"], "Flags evaluated locally with a cache; any change to a payments flag needs a second reviewer."),
    ("PostgreSQL migrations must be online", ["payments-db", "ledger-db", "user-db"], "No ALTER TABLE taking ACCESS EXCLUSIVE locks in business hours; lock_timeout = 5s; batches for backfills."),
    ("Connection pooling with PgBouncer", ["payments-db", "payments-service"], "Transaction pooling in front of payments-db; app pools sized per pod; alert at 80% saturation."),
    ("Search on Elasticsearch, not on the primary DB", ["search-service", "search-cluster", "reporting-service"], "Transaction search moved off payments-db; index lag up to 1 min is acceptable."),
    ("Circuit breakers on every third-party call", ["payment-gateway", "kyc-service", "currency-service"], "Breaker opens at 50% errors over 20 s; fallbacks: cached FX rates, manual KYC queue."),
    ("Payouts in batches through the partner bank", ["payouts-service", "bank-api"], "Payouts sent in batches every hour; bank-api rate limit 10 req/s; idempotency key per payout."),
    ("Observability standard: SLOs per critical service", ["api-gateway", "checkout-service", "payments-service"], "99.9% availability and p99 < 800 ms for checkout; burn-rate alerts page on-call."),
]


def adrs(budget: BudgetTracker) -> int:
    llm = chat_model("main", max_tokens=700, temperature=0.6)
    todo = [(i, a) for i, a in enumerate(ADRS) if not (DATA / "adrs" / f"ADR-{i + 1:03d}.md").exists()]

    def one(item) -> None:
        i, (title, services, decision) = item
        msg = [SystemMessage(STYLE), HumanMessage(
            f"Architecture Decision Record ADR-{i + 1:03d}: {title}. Services: {', '.join(services)}. "
            f"Decision (keep every fact): {decision}\n\nWrite it with sections: Status (Accepted), Context, "
            "Decision, Consequences (positive and negative), Alternatives considered. 220-320 words.")]
        body = text(llm, msg, budget, run_name=f"datagen.adr.{i + 1:03d}")
        write_doc(DATA / "adrs" / f"ADR-{i + 1:03d}.md",
                  {"id": f"ADR-{i + 1:03d}", "type": "adr", "title": title, "services": services},
                  f"# ADR-{i + 1:03d}: {title}\n\n{body}")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, todo))
    return len(todo)


def dump_services_yaml() -> None:
    data = [{"name": s.name, "team": s.team, "tier": s.tier, "kind": s.kind, "language": s.language,
             "depends_on": list(s.depends_on), "description": s.description} for s in SERVICES]
    (DATA / "services.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


app = typer.Typer(add_completion=False)


@app.command()
def main(budget_usd: float = 2.0) -> None:
    budget = BudgetTracker.from_config("datagen", run_limit=budget_usd)
    dump_services_yaml()
    print("service pages:", service_pages())
    print("postmortems:", postmortems(budget))
    print("runbooks:", runbooks(budget))
    print("adrs:", adrs(budget))
    print(f"cost: ${budget.spent:.4f} in {budget.calls} calls")


if __name__ == "__main__":
    app()
