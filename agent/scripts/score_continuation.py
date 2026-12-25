"""Grade the one follow-up trial on the original workstation. No network or model requests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.pilot_ids import local_pilot
from scripts.pilot_summary import price_check, verdict
from scripts.score_trial import prepare_trial
from streetops.artifacts import verify
from streetops.config import USD, Settings, default_data
from streetops.evaluation import REVIEW_RADII, review_bands, review_counts, review_patches, score
from streetops.masks import digest, load_mask
from streetops.store import Store

EVAL = Path(__file__).resolve().parents[1] / "evaluation"
NAME = "ny2-a03-ws"


def grade(workspace, benchmark):
    store = Store(Settings(workspace))
    reference = benchmark / "2.json"
    result = prepare_trial(NAME, benchmark, reference, store)
    t = result["trial"]
    if not t["scores"] or t["revision_scored"] != 1:
        raise ValueError("Need the original WS trial draft")
    job = local_pilot(workspace, t)
    events = store.events(job)

    def items(kind):
        return [e["data"] for e in events if e["kind"] == kind]

    def load(path):
        return json.loads((EVAL / path).read_bytes())

    a03 = load("reports/ny2-a03.json")["trial"]
    profile = load("profiles/pilot.json")
    snapshots = load("reports/pilot-receipts.json")
    with store.connection() as db:
        samples = db.execute(
            "select idem from jobs where actor='pilot' order by created"
        ).fetchall()
    if [x[0] for x in samples] != [j["id"] for j in snapshots["jobs"]] + [NAME]:
        raise ValueError("Expected the four matched pilots, no resampling")
    ledger = store.ledger()
    if (
        ledger["spent"]
        != snapshots["ledger_nano_usd"]["spent"] + sum(price_check(c) for c in t["calls"])
        or ledger["pending"]
        or ledger["spent"] > ledger["budget"]
        or t["scores"]["reference_sha256"] != a03["scores"]["reference_sha256"]
        or t["scores"]["scan_sha256"] != a03["scores"]["scan_sha256"]
        or store.job(job)["config"].get("transport") != "websocket"
    ):
        raise ValueError("Different inputs, tariff or settlement")
    path = verify(store, job, store.revision(job, 1)) / "mask.png"
    p, r = load_mask(path), load_mask(reference)
    bands = review_bands(p, r)
    measures = score(p, r, tolerances=REVIEW_RADII)
    review = {}
    for radius in REVIEW_RADII:
        patches, _ = review_patches(p, r, radius)
        review[str(radius)] = {
            **review_counts(bands, radius),
            **patches,
            "boundary_f1": measures[f"boundary_f1_{radius}"],
            "boundary_precision": measures[f"boundary_p_{radius}"],
            "boundary_recall": measures[f"boundary_r_{radius}"],
        }
    t["review"] = review
    t["transfers"] = items("transfer")
    t["count_seconds"] = sum(e["seconds"] for e in items("counted"))
    t["continuation_budget"] = items("continuation_budget")
    t["alert_counts"] = dict(
        sorted(Counter(a["kind"] for a in store.revision(job, 1)["meta"]["alerts"]).items())
    )
    result["matched_a03"] = verdict(a03, t, profile["comparison"])
    result["ledger_at_trial"] = {
        "estimated_usd": ledger["spent"] / USD,
        "pending_usd": ledger["pending"] / USD,
        "budget_usd": ledger["budget"] / USD,
        "remaining_usd": ledger["available"] / USD,
    }
    result["spec_sha256"] = digest(EVAL / "trials" / (NAME + ".json"))
    result["scope"] = (
        "One more development run on the same sheet. Different detail requests and outputs. Do not attribute price, time or quality changes solely to the transport."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--data", type=Path, default=default_data())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(grade(args.data, args.benchmark), indent=2, allow_nan=False) + "\n"
    )
