"""Audit how much of one development sheet's cost went to each token type, using receipts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from streetops.config import USD
from streetops.masks import digest
from streetops.provider import cost

REPORTS = Path(__file__).resolve().parents[1] / "evaluation" / "reports"
RATE_NANOS = {"ordinary": 2000, "read": 100, "write_30m": 2500, "write_12h": 5000, "output": 10000}


def read(name):
    return json.loads((REPORTS / (name + ".json")).read_bytes())


def summarize(items):
    totals = Counter()
    amount = 0
    for u in items:
        if u["input_tokens"] > 272000:
            raise ValueError("Long context requires an independent breakdown")
        details = u["input_tokens_details"]
        write = details.get("cache_write_tokens", 0)
        short = details.get("cache_write_tokens_details", {}).get("ttl_30m_tokens", 0)
        cached = details.get("cached_tokens", 0)
        totals.update(
            ordinary=u["input_tokens"] - cached - write,
            read=cached,
            write_30m=short,
            write_12h=write - short,
            output=u["output_tokens"],
        )
        amount += cost(u)
    by_kind = {k: totals[k] * rate for k, rate in RATE_NANOS.items()}
    if sum(by_kind.values()) != amount:
        raise ValueError("Category total mismatch")
    return dict(
        tokens=dict(totals),
        usd={k: v / USD for k, v in by_kind.items()},
        total=amount / USD,
        requests=len(items),
    )


def build(archive=None):
    trials = [read(x["id"]) for x in read("pilot-receipts")["jobs"]]
    original = trials[0]["baseline"]
    if archive:
        if digest(archive) != original["usage_source_sha256"]:
            raise ValueError("Unexpected receipts")
        old = summarize(
            [json.loads(row)["usage"] for row in archive.read_text().splitlines() if row]
        )
    else:
        old = read("costs")["arms"]["legacy"]
    if (
        old["requests"] != original["requests"]
        or old["total"] != original["api_usd"]
        or old["tokens"]["read"] != original["cached_tokens"]
        or old["tokens"]["output"] != original["output_tokens"]
        or sum(old["tokens"].values()) != original["input_tokens"] + original["output_tokens"]
        or {k: old["tokens"][k] * v / USD for k, v in RATE_NANOS.items()} != old["usd"]
        or round(sum(old["usd"].values()), 9) != old["total"]
    ):
        raise ValueError("Invalid historical reference")
    arms = {"legacy": old}
    for report in trials:
        t = report["trial"]
        uses = []
        for c in t["calls"]:
            if c["status"] == "refused" and c["spent"] == 0:
                continue
            u = c["usage"]
            uses.append(
                {
                    "input_tokens": u["input_tokens"],
                    "output_tokens": u["output_tokens"],
                    "input_tokens_details": {
                        "cached_tokens": u["cached_tokens"],
                        "cache_write_tokens": u["cache_write_tokens"],
                        "cache_write_tokens_details": {
                            "ttl_30m_tokens": u["cache_write_30m_tokens"]
                        },
                    },
                }
            )
        entry = summarize(uses)
        if entry["total"] != t["api_usd"] or t["id"] in arms:
            raise ValueError("Mismatched usage or duplicate trial")
        arms[t["id"]] = entry
    pilot = read("pilot")
    if (
        round(sum(x["total"] for name, x in arms.items() if name != "legacy"), 9)
        != pilot["estimated_usd"]
    ):
        raise ValueError("Wrong amount for online trials")
    return dict(
        model=trials[0]["trial"]["model"],
        currency="USD",
        price_scope="Standard, at most 272k input tokens, per request",
        date="2026-12-25",
        usd_per_million={k: v / 1000 for k, v in RATE_NANOS.items()},
        historical_usage_sha256=original["usage_source_sha256"],
        arms=arms,
        pilot_estimated_usd=pilot["estimated_usd"],
        pilot_limit_usd=pilot["budget_usd"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-receipts", type=Path)
    p.add_argument("--out", type=Path, default=REPORTS / "costs.json")
    a = p.parse_args()
    result = build(a.legacy_receipts)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for arm, r in result["arms"].items():
        print(arm, r["usd"], r["total"])
