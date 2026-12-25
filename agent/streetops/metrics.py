"""Evidence from the ledger. Never combine replay time, model time and human review."""

from __future__ import annotations

import json
from collections import Counter
from statistics import median, quantiles

from .config import USD
from .contracts import tiles
from .evaluation import ratio

ACTIVE = {"running", "queued"}
FINAL = {"approved", "rejected"}


def seconds(start, end):
    return round(max(0, end - start), 3) if start is not None and end is not None else None


def distribution(values, minimum=30):
    data = [x for x in values if x is not None]
    usable = len(data) >= minimum
    return {
        "n": len(data),
        "median": median(data) if usable else None,
        "p95": quantiles(data, n=100, method="inclusive")[94] if usable else None,
    }


def trace_measures(job, events):
    """The first published draft is immutable. Evaluate the producing attempt separately."""
    replay = job["mode"] == "replay"
    kinds = Counter(e["kind"] for e in events)
    model = [e["data"] for e in events if e["kind"] == "model"]
    result = {
        "queue_s": seconds(job["created"], job["started"]),
        "to_draft_s": seconds(job["created"], job["ready"]),
        "machine_s": seconds(job["started"], job["ready"]),
        "to_decision_s": seconds(job["created"], job["decided"]),
        "api_s": round(sum(x["seconds"] for x in model), 4),
        "backoff_s": sum(e["data"]["seconds"] for e in events if e["kind"] == "backoff"),
        "render_s": round(sum(e["data"]["seconds"] for e in events if e["kind"] == "rendered"), 4),
        "checkpoints_used": kinds["checkpoint_reused"],
        "rejected_tool_arguments": kinds["tool_rejected"],
        "tool_argument_validity": ratio(kinds["tool_valid"], kinds["proposal"]),
        "billing_unknown_events": sum(x["status"] == "unknown" for x in model),
        **{
            k: sum(x["usage"].get(k, 0) for x in model)
            for k in ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens")
        },
    }
    last_claim = max((i for i, e in enumerate(events) if e["kind"] == "claimed"), default=0)
    attempt = events[last_claim:]

    def entries(kind):
        return [e["data"] for e in attempt if e["kind"] == kind]

    required = {t["id"] for t in tiles(job["width"], job["height"])}
    observed = [t for x in entries("observed") for t in x["ids"]]
    selected = max((x["candidate"] for x in entries("rendered")), default=0)
    reviews = [t for x in entries("reviewed") if x["candidate"] == selected for t in x["ids"]]

    def coverage(seq):
        return len(set(seq) & required) / len(required)

    order = ["replayed", "rendered"] if replay else ["observed", "inventory", "rendered"]
    needs_review = job["mode"] == "max"
    if needs_review:
        order.extend(["reviewed", "verdict"])
    order.append("draft")
    pos = 0
    for e in attempt:
        if (
            pos < len(order)
            and e["kind"] == order[pos]
            and (
                e["kind"] not in ("reviewed", "inventory", "rendered", "verdict")
                or e["data"].get("candidate") == selected
            )
        ):
            pos += 1
    ok = pos == len(order) and (
        replay or (coverage(observed) == 1 and len(observed) == len(required))
    )
    if needs_review:
        ok = ok and coverage(reviews) == 1 and len(reviews) == len(required)
    edits = entries("edited")
    result.update(
        source_coverage=None if replay else coverage(observed),
        review_coverage=coverage(reviews) if needs_review else None,
        trajectory_pass=None if job["state"] in ACTIVE else ok,
        selected_candidate=selected or None,
        edit_fraction=(
            ratio(edits[-1]["changed_vs_initial"], edits[-1]["union_with_initial"])
            if edits
            else (0 if entries("approved") else None)
        ),
    )
    return result


def cohort(rows):
    states = Counter(x["state"] for x in rows)
    completed = sum(x["ready"] is not None for x in rows)
    decided = states["approved"] + states["rejected"]
    finished = sum(x["state"] not in ACTIVE for x in rows)
    first = sum(x["state"] == "approved" and x["revision"] == 1 for x in rows)
    cost = sum(x["spent"] for x in rows)
    pending = sum(x["pending"] for x in rows)
    # Only report final unit cost for closed cohorts with no unaccounted charges.
    closed = (
        finished == len(rows) and not states["review"] and not states["needs_check"] and not pending
    )
    return {
        "submitted": len(rows),
        "states": dict(states),
        "final_machine": finished,
        "drafts": completed,
        "completion": ratio(completed, finished),
        "first_pass_acceptance": ratio(first, decided),
        "decided": decided,
        "approved": states["approved"],
        "api_estimate_usd": cost / USD,
        "held_usd": pending / USD,
        "api_per_accepted_usd": ratio(cost / USD, states["approved"]) if closed else None,
        "to_draft_s": distribution(seconds(x["created"], x["ready"]) for x in rows),
        "to_approval_s": distribution(
            seconds(x["created"], x["decided"]) for x in rows if x["state"] == "approved"
        ),
        "wall_to_failure_s": distribution(
            seconds(x["created"], x["updated"])
            for x in rows
            if x["state"] in {"failed", "cancelled", "needs_check"}
        ),
    }


def summary(store):
    with store.connection() as con:
        con.execute("BEGIN")
        rows = con.execute("""SELECT mode,state,created,updated,ready,decided,revision,
          json_extract(config,'$.workflow') AS workflow,
          COALESCE(json_extract(config,'$.route'), CASE WHEN mode='replay' THEN 'replay' ELSE 'staged' END) AS route,
          COALESCE(SUM(c.spent),0) spent,
          COALESCE(SUM(CASE WHEN c.spent IS NULL THEN c.reserved ELSE 0 END),0) pending
          FROM jobs LEFT JOIN (SELECT job,spent,reserved FROM calls) c ON jobs.id=c.job
          GROUP BY jobs.id""").fetchall()
        money = store._ledger(con)
    cohorts = {}
    for row in rows:
        key = (row["workflow"], row["mode"], row["route"])
        cohorts.setdefault(key, []).append(row)
    return {
        "by_version": [
            dict(workflow=w, mode=m, route=r, **cohort(group))
            for (w, m, r), group in sorted(cohorts.items())
        ],
        "by_mode": {
            m: cohort([r for r in rows if r["mode"] == m]) for m in ("replay", "initial", "max")
        },
        "ledger": {
            (k + "_usd" if k != "requests" else k): v / USD if k != "requests" else v
            for k, v in money.items()
        },
    }


def public_job(store, job):
    row = store.job(job)
    public = {
        k: v
        for k, v in row.items()
        if k not in {"idem", "lease", "lease_until", "request_hash", "config", "cap"}
    }
    public["workflow"] = row["config"]["workflow"]
    public["model"] = row["config"]["model"]
    public["route"] = row["config"].get("route", "replay" if row["mode"] == "replay" else "staged")
    events = store.events(job)
    money = store.amounts(job)
    result = {
        **public,
        "events": events,
        "decision": store.decision(job),
        "metrics": trace_measures(row, events),
        "requests": money["requests"],
        "spent_usd": money["spent"] / USD,
        "pending_usd": money["pending"] / USD,
        "cap_usd": row["cap"] / USD,
    }
    if row["revision"]:
        record = store.revision(job, row["revision"])
        result["candidate"] = record["meta"]
        result["manifest_sha256"] = record["manifest"]
    return result


def prometheus(data):
    lines = []

    def add(name, values):
        lines.append(f"# TYPE streetops_{name} gauge")
        for labels, val in values:
            if val is not None:
                tags = (
                    "{" + ",".join(f"{k}={json.dumps(v)}" for k, v in labels.items()) + "}"
                    if labels
                    else ""
                )
                lines.append(f"streetops_{name}{tags} {val}")

    add(
        "jobs",
        [
            ({"mode": mode, "state": state}, group["states"].get(state, 0))
            for mode, group in data["by_mode"].items()
            for state in (
                "queued",
                "running",
                "needs_check",
                "failed",
                "cancelled",
                "review",
                "approved",
                "rejected",
            )
        ],
    )
    for k in ("completion", "first_pass_acceptance", "api_per_accepted_usd"):
        add(k, [({"mode": m}, g[k]) for m, g in data["by_mode"].items()])
    for k, v in data["ledger"].items():
        add("ledger_" + k, [({}, v)])
    return "\n".join(lines) + "\n"
