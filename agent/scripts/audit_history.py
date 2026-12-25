"""Regenerate historical cohort summaries offline. No scores from the new agent here."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
EMPTY = "AK_JUNEAU_1914_09_0007"


def table(path, key):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_id = {r[key]: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate legacy ID")
    return by_id


def describe(items):
    values = list(items)
    return {
        "n": len(values),
        "sum": sum(values),
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def summary(data):
    a, b, c = (
        data / name for name in ("legacy-review.csv", "legacy-costs.csv", "legacy-duration.json")
    )
    reviews = table(a, "sheet")
    costs = table(b, "sheet_id")
    times = json.loads(c.read_bytes())
    if not (len(reviews) == 25 and set(reviews) == set(costs) == set(times) and EMPTY in reviews):
        raise ValueError("Historical join or cohort changed")
    positives = [k for k in reviews if k != EMPTY]

    def scores(keys):
        return {
            "n": len(keys),
            **{
                metric: mean(float(reviews[k][metric]) for k in keys)
                for metric in ("iou", "precision", "recall", "f1", "kappa")
            },
        }

    slices = {}
    for city in sorted({r["city"] for r in reviews.values()}):
        subset = [k for k in positives if reviews[k]["city"] == city]
        if subset:
            slices[city] = scores(subset) | {
                "api_estimate_mean_usd": mean(float(costs[k]["estimated_api_usd"]) for k in subset),
                "agent_run_mean_s": mean(times[k] for k in subset),
            }
    return {
        "type": "legacy, assisted review, descriptive, values rounded at source",
        "source_sha256": {f.name: digest(f) for f in (a, b, c)},
        "coverage_scope": "25 completed initial runs, no estimate of overall task completion",
        "review_status_counts": dict(Counter(r["status"] for r in reviews.values())),
        "original_table_all": scores(reviews),
        "positive_macro": scores(positives),
        "disputed_reference": {
            "sheet": EMPTY,
            "original_review": reviews[EMPTY],
            "current_policy": "empty; old positive mask excluded from positive macro, never rewritten",
        },
        "positive_by_city": slices,
        "worst_positive": min(positives, key=lambda k: float(reviews[k]["iou"])),
        "api_estimated_usd": describe(float(r["estimated_api_usd"]) for r in costs.values()),
        "agent_run_seconds_excluding_setup": describe(times.values()),
        **{
            key: describe(int(r[key]) for r in costs.values())
            for key in ("api_requests", "input_tokens", "output_tokens")
        },
        "approval_unit_cost_usd": None,
        "time_saved": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = json.dumps(summary(ROOT / "data"), ensure_ascii=False, indent=2) + "\n"
    if a.out:
        a.out.write_text(result)
    else:
        print(result)
