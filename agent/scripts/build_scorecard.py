"""Publish an immutable, redacted pilot scorecard for the workbench. No private DB required."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
EVAL = PROJECT / "evaluation"
TARGET = PROJECT / "streetops" / "pilot-card.json"


def load(file):
    return json.loads((EVAL / file).read_bytes())


def continuation(pinned, original_spend):
    """Add the follow-up separately. Keep the original 45-metric cohort unchanged."""
    receipt = load("reports/a03-ws-receipt.json")
    raw = (EVAL / "reports/ny2-a03-ws.json").read_bytes()
    data = json.loads(raw)
    t = data["trial"]
    scores = t["scores"]
    spec = EVAL / "trials/ny2-a03-ws.json"
    if (
        hashlib.sha256(raw).hexdigest() != receipt["report_sha256"]
        or data["spec_sha256"] != hashlib.sha256(spec.read_bytes()).hexdigest()
        or t["workflow"] != json.loads(spec.read_bytes())["workflow"]
        or t["job"] != receipt["job"]
        or t["manifest_sha256"] != receipt["version_one"]
        or any(
            scores[k] != pinned[k] for k in ("scan_sha256", "reference_sha256", "size_wh", "policy")
        )
        or data["release"] != "blocked"
        or t["pending_usd"]
        or t["revision_scored"] != 1
        or round(original_spend + t["api_usd"], 9) != data["ledger_at_trial"]["estimated_usd"]
    ):
        raise ValueError("A03.1 receipt, source, policy or ledger mismatch")
    return dict(
        name="A03.1",
        iou=scores["iou"],
        bf5=scores["boundary_f1_5"],
        calls=t["requests"],
        usd=t["api_usd"],
        seconds=t["metrics"]["to_draft_s"],
        review=t["review"],
    )


def interior_summary():
    """Bind the newer offline review to the same four Sol arms and their receipts."""
    study = load("reports/sol-a04.json")
    control = load("reports/sol-a04-control.json")
    audit = load("reports/interior-a04.json")
    if (
        study["trial"] != load("trials/sol-a04.json")
        or control["trial"]["sample"] != study["trial"]["sample"]
        or [row["city"] for row in audit["sheets"]] != study["trial"]["order"]
        or audit["bindings"]
        != {
            name: hashlib.sha256((EVAL / "reports" / name).read_bytes()).hexdigest()
            for name in ("sol-a04.json", "sol-a04-control.json")
        }
        or audit["evaluator_sha256"]
        != hashlib.sha256((PROJECT / "scripts/review_interior.py").read_bytes()).hexdigest()
        or (audit["edge_pct"], audit["tolerance_px"], audit["extra_api_usd"]) != (10, 15, 0)
    ):
        raise ValueError("Interior review no longer matches its study or evaluator")
    return {
        arm: dict(
            miss=row["miss_rate"],
            extra=row["extra_rate"],
            hits=row["sites"]["projection"]["hits"],
            sites=row["sites"]["projection"]["sites"],
            usd=row["usd_per_draft"],
            seconds=row["seconds_per_draft"],
        )
        for arm, row in audit["summary"].items()
    }


def rule_summary():
    """Show both versions with the same selection cost and the same image payload."""
    trial = load("trials/sol-a05.json")
    report = load("reports/sol-a05.json")
    if (
        report["trial"] != trial
        or len(report["sheets"]) != 3
        or (trial["edge_pct"], trial["tolerance_px"]) != (10, 15)
        or any(
            row["arms"]["off"]["views_sha256"] != row["arms"]["rules"]["views_sha256"]
            for row in report["sheets"]
        )
    ):
        raise ValueError("Unmatched rule memory trial")
    return {
        arm: dict(
            miss=row["miss_rate"],
            extra=row["extra_rate"],
            hits=row["sites"]["core"]["any_overlap"],
            sites=row["sites"]["core"]["sites"],
            usd=row["standalone_usd"],
            seconds=row["standalone_seconds"],
        )
        for arm, row in report["total"].items()
    }


def scorecard():
    pilot = load("reports/pilot.json")
    definitions = list(csv.DictReader((EVAL / "matrix.csv").read_text().splitlines()))
    grades = load("reports/evidence.json")
    limits = load("profiles/pilot.json")["comparison"]
    receipts = load("reports/pilot-receipts.json")["jobs"]
    table = []
    versions = grades["versions"]
    if [r["id"].rsplit("-", 1)[1].upper() for r in receipts] != versions:
        raise ValueError("Receipt order mismatches grade columns")
    if (
        pilot["release"] != "blocked"
        or pilot["inference_runs"] != len(versions)
        or pilot["frozen_development_sheets"] != 1
    ):
        raise ValueError("This view is restricted to this single development sheet")
    for m, g in zip(definitions, grades["rows"], strict=True):
        if m["id"] != g["id"] or m["metric"] != g["metric"] or len(g["readings"]) != len(versions):
            raise ValueError("Grade and definition disagree")
        table.append(
            {
                **{
                    field: m[field]
                    for field in [
                        "id",
                        "dimension",
                        "metric",
                        "population",
                        "source",
                        "definition_zh",
                        "decision_zh",
                    ]
                },
                **{field: g[field] for field in ["note", "status", "readings"]},
            }
        )
    arms = []
    for row in pilot["rows"]:
        if row[1] not in ("历史", "在线"):
            continue
        arms.append(
            dict(
                name="Archive" if row[1] == "历史" else row[0].split(" · ")[-1],
                iou=row[3],
                bf5=row[4],
                calls=row[6],
                usd=row[7],
                seconds=row[8],
            )
        )
    if [a["name"] for a in arms] != ["Archive", *versions]:
        raise ValueError("Unexpected arm order")
    if round(sum(a["usd"] for a in arms[1:]), 9) != pilot["estimated_usd"]:
        raise ValueError("Unexpected pilot total")
    review = load("reports/review-v2.json")
    if review["release_gate"] or review["profile"] != "review-v2":
        raise ValueError("Review sensitivity must stay separate from release criteria")
    for arm in arms:
        key = "legacy" if arm["name"] == "Archive" else "ny2-" + arm["name"].lower()
        [case] = [row for row in review["arms"] if row["id"] == key]
        arm["review"] = case["results"]
        if arm["review"]["5"]["boundary_f1"] != arm["bf5"]:
            raise ValueError("Frozen BF1 at 5px must match")
    pinned = load("reports/ny2-a03.json")["trial"]["scores"]
    if (
        review["arms"][-1]["prediction_sha256"] != pinned["prediction_sha256"]
        or review["arms"][-1]["reference_sha256"] != pinned["reference_sha256"]
        or review["size_wh"] != pinned["size_wh"]
    ):
        raise ValueError("Pilot regions must be bound to the original A03 mask and scan")
    first = arms[0]
    return dict(
        date=load("reports/costs.json")["date"],
        scope="NY2 pilot",
        profile=pilot["profile"],
        thresholds=dict(
            iou=first["iou"] - limits["iou_drop_max"],
            bf5=first["bf5"] - limits["boundary_f1_drop_max"],
        ),
        spend=pilot["estimated_usd"],
        followup=continuation(pinned, pilot["estimated_usd"]),
        release=pilot["release"],
        review={
            k: review[k] for k in ("profile", "radii_px", "default_px", "release_gate", "size_wh")
        },
        navigation=dict(
            scan=pinned["scan_sha256"],
            mask=pinned["prediction_sha256"],
            windows=[
                dict(box=w["box"], pixels={k: r["fp"] + r["fn"] for k, r in w["arms"][-1].items()})
                for w in review["wide_regions"]
            ],
        ),
        versions=versions,
        arms=arms,
        metrics=table,
        interior=interior_summary(),
        rules=rule_summary(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TARGET)
    out = parser.parse_args().out
    out.write_text(json.dumps(scorecard(), ensure_ascii=False, allow_nan=False, indent=2) + "\n")
