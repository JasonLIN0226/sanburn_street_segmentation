"""Audit a blinded, paired human work study from a CSV of aggregate effort and signed outcomes.

Each block has two sheets and two workers. Each worker sees each physical sheet at
most once, swaps conditions on the second sheet and is never the adjudicator.
All attempted labor and charges belong to their arm, including rework and rejects.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from streetops.evaluation import ratio
from streetops.experiments import cluster_delta

ARMS = ("manual", "assisted")
COSTS = ("api_usd", "compute_usd", "storage_usd", "labor_usd")
FIELDS = (
    "block",
    "period",
    "city",
    "sheet",
    "scan_sha256",
    "policy",
    "workflow",
    "arm",
    "operator",
    "adjudicator",
    "blind",
    "accepted",
    "critical_defects",
    "active_seconds",
    "elapsed_seconds",
    "labor_usd",
    "api_usd",
    "compute_usd",
    "storage_usd",
)


def amount(value):
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError("Require finite nonnegative readings")
    return n


def audit(rows):
    if not rows:
        raise ValueError("No human sessions. Do not impute missing time or cost.")
    sheets = defaultdict(dict)
    blocks = defaultdict(list)
    conditions = set()
    seen_scans = {}
    for raw in rows:
        if set(raw) != set(FIELDS) or any(
            not isinstance(v, str) or not v.strip() for v in raw.values()
        ):
            raise ValueError("Every field, including each cost component, must be observed")
        row = {k: v.strip() for k, v in raw.items()}
        sheet = row["sheet"]
        arm = row["arm"]
        if arm not in ARMS or arm in sheets[sheet]:
            raise ValueError("Unknown or duplicate arm")
        if (
            row["period"] not in ("1", "2")
            or row["blind"] != "1"
            or row["accepted"] not in ("0", "1")
        ):
            raise ValueError("Expected first/second period and blinded 0/1 decisions")
        row["accepted"] = bool(int(row["accepted"]))
        row["critical_defects"] = int(row["critical_defects"])
        if row["critical_defects"] < 0 or (row["critical_defects"] and row["accepted"]):
            raise ValueError("No accepted sheet may have outstanding critical defects")
        sha = row["scan_sha256"]
        if (
            len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
            or seen_scans.setdefault(sha, sheet) != sheet
        ):
            raise ValueError("Missing or repeated source scan")
        for key in (*COSTS, "active_seconds", "elapsed_seconds"):
            row[key] = amount(row[key])
        if not 0 < row["active_seconds"] <= row["elapsed_seconds"]:
            raise ValueError("Missing or incompatible active and elapsed times")
        if row["labor_usd"] <= 0:
            raise ValueError("Missing cost of labor")
        if arm == "manual" and row["api_usd"]:
            raise ValueError("The manual arm must start from scratch")
        sheets[sheet][arm] = row
        blocks[row["block"]].append(row)
        conditions.add((row["policy"], row["workflow"]))
    if len(conditions) != 1:
        raise ValueError("Separate policies and workflow versions")
    for pair in sheets.values():
        if set(pair) != set(ARMS):
            raise ValueError("Missing paired arm")
        a, b = pair["manual"], pair["assisted"]
        if any(a[k] != b[k] for k in ["scan_sha256", "city", "block", "period", "adjudicator"]):
            raise ValueError("Unmatched physical sheet, group, or adjudicator")
        if a["operator"] == b["operator"]:
            raise ValueError("An operator must not see the same sheet twice")
    for block in blocks.values():
        workers = {r["operator"] for r in block}
        if (
            len(block) != 4
            or len(workers) != 2
            or any(r["adjudicator"] in workers for r in block)
            or Counter(r["period"] for r in block) != {"1": 2, "2": 2}
        ):
            raise ValueError(
                "Require two periods, two distinct operators and independent adjudication"
            )
        for who in workers:
            if {r["arm"] for r in block if r["operator"] == who} != set(ARMS):
                raise ValueError("Operator order is unbalanced")
    result = {"sheets": len(sheets), "blocks": len(blocks), "arms": {}}
    for arm in ARMS:
        # Values are full-session costs aggregated across the initial run and all retries.
        records = [pair[arm] for pair in sheets.values()]
        totals = {k: math.fsum(r[k] for r in records) for k in COSTS}
        bill = sum(totals.values())
        approved = sum(x["accepted"] for x in records)
        result["arms"][arm] = dict(
            attempts=len(records),
            accepted=approved,
            critical_defects=sum(x["critical_defects"] for x in records),
            active_seconds=math.fsum(r["active_seconds"] for r in records),
            mean_elapsed_seconds=mean(r["elapsed_seconds"] for r in records),
            cost=totals,
            total_usd=bill,
            usd_per_accepted=ratio(bill, approved),
        )
    clean = all(
        r["accepted"] and r["critical_defects"] == 0
        for pair in sheets.values()
        for r in pair.values()
    )
    manual, assisted = (result["arms"][k] for k in ARMS)
    result["paired_comparability"] = clean
    result["active_time_saved_fraction"] = (
        1 - assisted["active_seconds"] / manual["active_seconds"] if clean else None
    )
    result["unit_cost_saved_fraction"] = (
        1 - assisted["usd_per_accepted"] / manual["usd_per_accepted"] if clean else None
    )
    result["paired_active_seconds_delta"] = (
        cluster_delta(
            [
                dict(
                    sheet=s,
                    city=p["manual"]["city"],
                    old=p["manual"]["active_seconds"],
                    new=p["assisted"]["active_seconds"],
                )
                for s, p in sheets.items()
            ]
        )
        if clean
        else None
    )
    result["interpretation"] = (
        "Descriptive crossover. Missing quality blocks savings claims. Estimates do not correct for reviewer or order effects."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        print(json.dumps(audit(list(csv.DictReader(f))), indent=2, allow_nan=False))
