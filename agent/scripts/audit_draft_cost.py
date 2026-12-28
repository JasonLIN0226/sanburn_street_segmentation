"""Offline, receipt-only cost gate. Inputs are local exports, never model requests."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

PRICES = dict(ordinary=2000, read=100, writes=2500, visible=10000, reasoning=10000)
STAGES = dict(
    record_source_batch="survey",
    view_source_details="zoom",
    submit_roads="trace",
    review_geometry="review",
    decide_polygons="review",
)


def audit(rows, version, target):
    """Reconcile short-context 30-minute rates. Refuse unmatched or incomplete exports."""
    totals = defaultdict(lambda: defaultdict(int))
    drawing = 0
    seen = set()
    for row in rows:
        if row["version"] != version:
            continue
        sheet = row["sheet"]
        step = row["step"]
        stage = STAGES[row["name"]]
        if (sheet, step) in seen or step.startswith("sheet.") != (stage != "review"):
            raise ValueError("Duplicate or misplaced request")
        seen.add((sheet, step))
        inp, read, writes, out, reason = map(
            int,
            (
                row[k]
                for k in ("input_tokens", "cached_tokens", "writes", "output_tokens", "reasoning")
            ),
        )
        counts = dict(
            ordinary=inp - read - writes,
            read=read,
            writes=writes,
            visible=out - reason,
            reasoning=reason,
        )
        cost = sum(counts[k] * rate for k, rate in PRICES.items())
        if min(counts.values()) < 0 or inp > 272000 or cost != Decimal(row["dollars"]) * 10**9:
            raise ValueError("Invalid usage or unsupported price")
        if stage == "trace":
            drawing += out * PRICES["visible"]
        data = totals[sheet]
        data[stage] += cost
        if stage != "review":
            for k, v in counts.items():
                data[k] += v * PRICES[k]
    if not totals or any(set(STAGES.values()) - d.keys() for d in totals.values()):
        raise ValueError("Need complete survey, zoom, drawing and review receipts")
    avg = {k: mean(d[k] for d in totals.values()) / 1e9 for k in next(iter(totals.values()))}
    ceiling = target - avg["review"] - avg["visible"] - avg["reasoning"]
    return dict(
        sheets=len(totals),
        mean_usd=avg,
        target_usd=target,
        input_allowance_at_fixed_output=ceiling,
        free_zoom_and_drawing_input=avg["survey"] + avg["review"] + drawing / len(totals) / 1e9,
        free_cache_reads=sum(avg[k] for k in ("survey", "zoom", "trace", "review")) - avg["read"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipts", type=Path)
    cli.add_argument("--version", default="A39")
    cli.add_argument("--target", type=float, default=0.2)
    args = cli.parse_args()
    with args.receipts.open(encoding="utf-8-sig", newline="") as src:
        print(json.dumps(audit(list(csv.DictReader(src)), args.version, args.target), indent=2))
