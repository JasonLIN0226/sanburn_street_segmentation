"""Score frozen masks on an aligned review grid and reconcile per-call costs offline.

This command consumes verified local first revisions and their job receipts. Model
inputs, response text, private identifiers and native locations stay out of reports.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_self_review import disk, patches, score_grid
from streetops.config import USD
from streetops.masks import digest, load_mask
from streetops.provider import cost as sol_cost


def cost(payload, model):
    """Historical short and long token rates for the A03.10 profile audit."""
    if model not in ("gpt-6.2-sol", "gpt-6.3-astra"):
        raise ValueError("Unrecognized historical model")
    return sol_cost(payload) * (4 if model == "gpt-6.3-astra" else 1)


def call_measurements(job, model, effort):
    """Reprice token buckets per request, without adding reasoning to total output."""
    tools = {e["data"]["step"]: e["data"]["tool"] for e in job["events"] if e["kind"] == "proposal"}
    rows = []
    for event in job["events"]:
        if event["kind"] != "model":
            continue
        rec = event["data"]
        u = rec["usage"]
        if rec["spent"] is None:
            raise ValueError("Unsettled generation")
        row = dict(
            step=rec["step"],
            tool=tools.get(rec["step"]),
            state=rec["status"],
            seconds=rec["seconds"],
            nanodollars=rec["spent"],
        )
        if not u:
            if rec["spent"] or rec["status"] != "refused":
                raise ValueError("Missing usage")
            rows.append(row)
            continue
        if (u["model"] != model and not u["model"].startswith(model + "-")) or u.get(
            "effort", effort
        ) != effort:
            raise ValueError("Generation profile mismatch")
        read = u["cached_tokens"]
        short = u["cache_write_30m_tokens"]
        long = u["cache_write_tokens"] - short
        n = u["input_tokens"]
        out = u["output_tokens"]
        r = u.get("reasoning_tokens")
        if r is not None and (type(r) is not int or not 0 <= r <= out):
            raise ValueError("Reasoning is a subset of output")
        payload = dict(
            input_tokens=n,
            output_tokens=out,
            input_tokens_details=dict(
                cached_tokens=read,
                cache_write_tokens=short + long,
                cache_write_tokens_details=dict(ttl_30m_tokens=short, ttl_12h_tokens=long),
            ),
        )
        if cost(payload, model) != rec["spent"]:
            raise ValueError("Usage ledger mismatch")
        raw_input = cost({**payload, "output_tokens": 0}, model)
        row.update(
            input_tokens=n,
            regular=n - read - short - long,
            read=read,
            write_30m=short,
            write_12h=long,
            output_tokens=out,
            reasoning_tokens=r,
            input_nanodollars=raw_input,
        )
        rows.append(row)
    total = sum(r["nanodollars"] for r in rows)
    if len(rows) != job["requests"] or total != round(job["spent_usd"] * USD):
        raise ValueError("Receipt mismatch")
    counts = [r for r in rows if "input_tokens" in r]
    stats = {
        k: sum(r[k] for r in counts)
        for k in ("input_tokens", "output_tokens", "regular", "read", "write_30m", "write_12h")
    }
    in_spend = sum(r["input_nanodollars"] for r in counts)
    reasoning = [r["reasoning_tokens"] for r in counts]
    stats.update(
        reasoning_tokens=sum(reasoning) if reasoning and None not in reasoning else None,
        calls=len(rows),
        usd=total / USD,
        input_usd=in_spend / USD,
        output_usd=(total - in_spend) / USD,
        seconds=job["metrics"]["to_draft_s"],
        api_seconds=round(sum(r["seconds"] for r in rows), 4),
        failed_seconds=round(job["updated"] - job["created"], 3) if job["ready"] is None else None,
        rejected_arguments=job["metrics"]["rejected_tool_arguments"],
        detail_rounds=sum(e["kind"] == "details" for e in job["events"]),
        detail_crops=sum(
            len(e["data"]["regions"]) for e in job["events"] if e["kind"] == "details"
        ),
        initial_cached_tokens=counts[0]["read"] if counts else None,
        steps=rows,
    )
    return stats


def project(mask, shape):
    if (
        mask.ndim != 2
        or abs(shape[0] - mask.shape[0] * shape[1] / mask.shape[1]) > 1
        or any(m > s for m, s in zip(shape, mask.shape, strict=True))
    ):
        raise ValueError("Expected the aligned native grid or its sampled review grid")
    return cv2.resize(np.uint8(mask), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0


def largest_missing(original, reference, size):
    missing, _ = patches(original, reference, disk(size, reference.shape, 15))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(missing), connectivity=8)
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind="stable") + 1
    return ids, order


class Evaluation:
    """Anchor all local diagnostics on the same unedited control, without re-ranking."""

    def __init__(self, parent, reference, pre_edit=None):
        self.shape = parent.shape
        self.size = parent.shape[::-1]
        self.reference = reference > 0
        self.control = project(parent, reference.shape)
        self.ids, self.order = largest_missing(self.control, self.reference, self.size)
        if pre_edit is not None and pre_edit.shape != reference.shape:
            raise ValueError("Historical canvas alignment")
        self.pre = None if pre_edit is None else pre_edit > 0

    def grade(self, mask):
        if mask.shape != self.shape:
            raise ValueError("Candidate scan dimensions differ")
        ref = self.reference
        pred = project(mask, ref.shape)
        quality = score_grid(pred, ref, self.size)
        hits = np.bincount(self.ids[pred], minlength=len(self.order) + 1)[self.order]
        areas = np.bincount(self.ids.ravel(), minlength=len(self.order) + 1)[self.order]
        n = min(5, len(areas))
        quality.update(
            baseline_miss_areas=areas.tolist(),
            baseline_miss_covered=hits.tolist(),
            top5_area=int(areas[:n].sum()),
            top5_covered=int(hits[:n].sum()),
            added_in_reference=int(np.count_nonzero(pred & ~self.control & ref)),
            added_outside_reference=int(np.count_nonzero(pred & ~self.control & ~ref)),
            lost_in_reference=int(np.count_nonzero(~pred & self.control & ref)),
            removed_outside_reference=int(np.count_nonzero(~pred & self.control & ~ref)),
        )
        if self.pre is not None:
            changed = self.pre ^ ref
            quality.update(
                review_changed=int(changed.sum()),
                review_matched=int(np.count_nonzero(changed & (pred == ref))),
                review_removed_repainted=int(np.count_nonzero(self.pre & ~ref & pred)),
            )
        return quality


def check_draft(path, job):
    meta = job["candidate"]
    if (
        job["revision"] != 1
        or meta["source_sha256"] != job["source"]
        or digest(path / "mask.png") != meta["mask_sha256"]
    ):
        raise ValueError("Expected a bound, unedited draft")
    mask = load_mask(path / "mask.png")
    if not np.array_equal(mask, load_mask(path / "labelme.json")):
        raise ValueError("LabelMe round trip failed")
    return mask


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path, help="Control revision directory")
    cli.add_argument("reference", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--pre-edit-grid", type=Path)
    cli.add_argument("--receipt", type=Path, help="Optional local job receipt JSON")
    cli.add_argument(
        "--effort",
        choices=["low", "medium", "high", "xhigh", "max"],
        help="Required for older receipts without effort",
    )
    args = cli.parse_args()
    if digest(args.parent / "source.png") != digest(args.candidate / "source.png"):
        cli.error("Different source images")
    ref = load_mask(args.reference)
    baseline = load_mask(args.parent / "mask.png")
    pre = load_mask(args.pre_edit_grid) if args.pre_edit_grid else None
    result = {}
    if args.receipt:
        job = json.loads(args.receipt.read_bytes())
        effort = job.get("effort") or args.effort
        if not effort or (args.effort and args.effort != effort):
            cli.error("Missing or mismatched effort")
        result["usage"] = call_measurements(job, job["model"], effort)
        mask = check_draft(args.candidate, job)
    else:
        mask = load_mask(args.candidate / "mask.png")
    result["quality"] = Evaluation(baseline, ref, pre).grade(mask)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
