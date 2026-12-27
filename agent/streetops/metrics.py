"""Evidence from the ledger. Never combine replay time, model time and human review."""

from __future__ import annotations

import json
import time
from collections import Counter
from statistics import mean, median, quantiles

from . import scheduling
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


def diagnostics(events):
    """Scope repeated accepted tool inputs to one candidate, excluding checkpoint replays.

    The same unchanged verdict after a *different* render is not a loop. A duplicate
    proposal after rejection has no accepted predecessor. A flag is for investigation.
    """
    seen, restored, rejected = set(), set(), set()
    same = counted = repairs = repair_spend = 0
    priced = True
    for event in events:
        kind, data = event["kind"], event["data"]
        step = data.get("step")
        if kind in ("claimed", "rendered"):
            seen.clear()
            restored.clear()
        if kind == "checkpoint_reused":
            restored.add(step)
        if kind == "tool_rejected" and step:
            rejected.add(step.rsplit(".", 1)[0])
        if kind == "model" and step and step.rsplit(".", 1)[0] in rejected:
            repairs += 1
            if data.get("spent") is None:
                priced = False
            else:
                repair_spend += data["spent"]
        if kind != "tool_valid" or step in restored or not data.get("input_sha256"):
            continue
        key = (data["tool"], data["input_sha256"])
        counted += 1
        same += int(key in seen)
        seen.add(key)
    return {
        "valid_fingerprints": counted,
        "repeated_valid_inputs": same,
        "repeat_fraction": ratio(same, counted),
        "repair_attempts": repairs,
        "repair_api_usd": repair_spend / USD if priced else None,
    }


def trial_label(row):
    """Show only reserved pilot identifiers. Never expose arbitrary idempotency keys."""
    import re

    if row.get("actor") == "pilot" and row.get("idem") == "ny2-a03-ws":
        return "A03.1"
    if row.get("actor") == "pilot" and re.fullmatch(r"ny2-a[0-9]{2}", row.get("idem", "")):
        return row["idem"].split("-")[-1].upper()
    return None


def trace_measures(job, events):
    """The first published draft is immutable. Evaluate the producing attempt separately."""
    replay = job["mode"] == "replay"
    kinds = Counter(e["kind"] for e in events)
    model = [e["data"] for e in events if e["kind"] == "model"]
    result = {
        "diagnostics": diagnostics(events),
        "queue_s": seconds(job["created"], job["started"]),
        "to_draft_s": seconds(job["created"], job["ready"]),
        "machine_s": seconds(job["started"], job["ready"]),
        "to_decision_s": seconds(job["created"], job["decided"]),
        "api_s": round(sum(x["seconds"] for x in model), 4),
        "backoff_s": sum(e["data"]["seconds"] for e in events if e["kind"] == "backoff"),
        "render_s": round(sum(e["data"]["seconds"] for e in events if e["kind"] == "rendered"), 4),
        "dispatch_deferrals": kinds["deferred"],
        "scheduled_wait_s": round(
            sum(e["data"]["seconds"] for e in events if e["kind"] == "deferred"), 3
        ),
        "checkpoints_used": kinds["checkpoint_reused"],
        "survey_reused": bool(kinds["survey_reused"]),
        "count_drift": kinds["count_drift"],
        "rejected_tool_arguments": kinds["tool_rejected"],
        "tool_argument_validity": ratio(kinds["tool_valid"], kinds["proposal"]),
        "billing_unknown_events": sum(x["status"] == "unknown" for x in model),
        **{
            k: sum(x["usage"].get(k, 0) for x in model)
            for k in ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens")
        },
    }
    # Legacy call receipts did not record the provider's reasoning breakdown.
    if model and all("reasoning_tokens" in x["usage"] for x in model):
        result["reasoning_tokens"] = sum(x["usage"]["reasoning_tokens"] for x in model)
    transfers = [e["data"] for e in events if e["kind"] == "transfer"]
    # Missing instrumentation in historical jobs must not look like a zero-byte transfer.
    if transfers:
        result["transport"] = {
            "attempted_json_bytes": sum(x["json_bytes"] for x in transfers),
            "image_occurrences": sum(x["images"] for x in transfers),
            "count_requests": sum(x["phase"] == "count" for x in transfers),
            "continuations": sum(x["continuation"] for x in transfers),
            "fallbacks": kinds["http_fallback"],
        }
        if probes := sum(x.get("shape_probes", 0) for x in transfers):
            result["transport"]["shape_probes"] = probes
            result["transport"]["source_views"] = result["transport"]["image_occurrences"] - probes
    last_claim = max((i for i, e in enumerate(events) if e["kind"] == "claimed"), default=0)
    attempt = events[last_claim:]
    result["degraded"] = any(e["kind"] == "degraded" for e in attempt)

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
    independent = job["mode"] == "self_review"
    if independent:
        order = ["parent_verified", "reviewed", "inventory", "rendered", "verdict"]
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
        replay or independent or (coverage(observed) == 1 and len(observed) == len(required))
    )
    if independent:
        needs_review = True
        observed = reviews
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


def cohort(rows, *, now=None):
    now = time.time() if now is None else now

    def oldest(state, field):
        return max(
            (seconds(r[field], now) for r in rows if r["state"] == state and r[field] is not None),
            default=None,
        )

    samples = [
        r["active_seconds"]
        for r in rows
        if r["state"] in FINAL and r.get("active_seconds") is not None
    ]
    burden = []
    for r in rows:
        if r["state"] == "approved":
            if r["revision"] == 1:
                burden.append(0.0)
            elif r.get("changed_vs_initial") is not None and r.get("union_with_initial"):
                burden.append(r["changed_vs_initial"] / r["union_with_initial"])
    expired = sum(
        r["state"] == "running" and r.get("lease_until") is not None and r["lease_until"] <= now
        for r in rows
    )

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
        "oldest_waiting_s": oldest("queued", "updated"),
        "oldest_review_s": oldest("review", "ready"),
        "expired_leases": expired,
        "active_review_samples": len(samples),
        "mean_recorded_active_s": mean(samples) if samples else None,
        "correction_samples": len(burden),
        "mean_approved_edit_fraction": mean(burden) if burden else None,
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
        stamp = time.time()
        result = con.execute("""WITH latest AS
            (SELECT job,MAX(seq) AS seq FROM events WHERE kind='edited' GROUP BY job),
            charges AS (SELECT job, SUM(spent) AS total_spend,
                       SUM(CASE WHEN spent IS NULL THEN reserved ELSE 0 END) AS held
                       FROM calls GROUP BY job)
          SELECT j.mode,j.state,j.created,j.updated,j.ready,j.decided,j.revision,j.lease_until,
          json_extract(j.config,'$.workflow') AS workflow,
          COALESCE(json_extract(j.config,'$.route'), CASE WHEN j.mode='replay' THEN 'replay' ELSE 'staged' END) AS route,
          COALESCE(json_extract(j.config,'$.transport'), CASE WHEN j.mode='replay' THEN 'offline' ELSE 'http' END) AS transport,
          COALESCE(c.total_spend,0) spent, COALESCE(c.held,0) pending,
          json_extract(d.decision,'$.active_seconds') active_seconds,
          json_extract(e.data,'$.changed_vs_initial') changed_vs_initial,
          json_extract(e.data,'$.union_with_initial') union_with_initial
          FROM jobs j LEFT JOIN charges c ON j.id=c.job
          LEFT JOIN decisions d ON j.id=d.job
          LEFT JOIN latest l ON j.id=l.job LEFT JOIN events e ON e.seq=l.seq""")
        rows = [dict(r) for r in result]
        money = store._ledger(con)
        queue = scheduling.snapshot(con, store.settings, stamp)
    cohorts = {}
    for row in rows:
        key = (row["workflow"], row["mode"], row["route"], row["transport"])
        cohorts.setdefault(key, []).append(row)
    return {
        "scheduler": queue,
        "by_version": [
            dict(workflow=w, mode=m, route=r, transport=t, **cohort(group, now=stamp))
            for (w, m, r, t), group in sorted(cohorts.items())
        ],
        "by_mode": {
            m: cohort([r for r in rows if r["mode"] == m], now=stamp)
            for m in ("replay", "initial", "max", "self_review")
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
    public["trial_label"] = trial_label(row)
    public["workflow"] = row["config"]["workflow"]
    public["transport"] = row["config"].get(
        "transport", "offline" if row["mode"] == "replay" else "http"
    )
    public["model"] = row["config"]["model"]
    public["effort"] = row["config"].get("effort")
    public["strategy"] = row["config"].get("strategy")
    for key in ("memory", "street_policy", "trim_overlap", "guard"):
        if key in row["config"]:
            public[key] = row["config"][key]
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
    if row["state"] == "queued":
        with store.connection() as con:
            result["scheduling"] = scheduling.waiting(con, row, store.settings, time.time())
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
    for k in (
        "completion",
        "first_pass_acceptance",
        "api_per_accepted_usd",
        "oldest_waiting_s",
        "oldest_review_s",
        "expired_leases",
        "active_review_samples",
        "mean_recorded_active_s",
        "correction_samples",
        "mean_approved_edit_fraction",
    ):
        add(k, [({"mode": m}, g[k]) for m, g in data["by_mode"].items()])
    for k, v in data.get("scheduler", {}).items():
        if k == "circuit":
            add(
                "provider_circuit",
                [({"state": s}, int(s == v)) for s in ("closed", "open", "half_open", "probing")],
            )
        else:
            add("scheduler_" + k, [({}, v)])
    for k, v in data["ledger"].items():
        add("ledger_" + k, [({}, v)])
    return "\n".join(lines) + "\n"
