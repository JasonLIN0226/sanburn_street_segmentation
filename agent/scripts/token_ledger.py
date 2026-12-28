"""Break down one sheet's settled, standard Sol calls without exporting their content."""

import argparse
import json
import re
from pathlib import Path

from scripts.cost_breakdown import RATE_NANOS, summarize
from streetops.config import MODEL, USD

# Phases follow the returned tool, not the contents of the incoming image bundle.
PHASE = {
    "record_network": "source",
    "record_source_batch": "source",
    "view_source_details": "zoom",
    "submit_roads": "trace",
}


def ledger(receipts):
    """Count *all* paid attempts. Reject incomplete or inconsistent accounting."""
    calls = []
    settled = set()
    spent = 0
    for r in receipts:
        step = r["step"]
        if not re.fullmatch(r"(?:(?:retrace\.)?sheet\.\d+|geometry_review|repair)\.\d+", step):
            raise ValueError("Unsupported step")
        if r["state"] == "refused" and r["spent"] == 0 and not r.get("usage"):
            continue
        if r["state"] not in ("done", "invalid"):
            raise ValueError("Unsettled or unsupported charge")
        if r["state"] == "done":
            if step in settled:
                raise ValueError("Duplicate completed step")
            settled.add(step)
        u = r["usage"]
        if u["model"] != MODEL and not u["model"].startswith(MODEL + "-"):
            raise ValueError("Wrong model")
        details = {
            "cached_tokens": u["cached_tokens"],
            "cache_write_tokens": u["cache_write_tokens"],
            "cache_write_tokens_details": {"ttl_30m_tokens": u["cache_write_30m_tokens"]},
        }
        entry = summarize(
            [
                {
                    "input_tokens": u["input_tokens"],
                    "input_tokens_details": details,
                    "output_tokens": u["output_tokens"],
                }
            ]
        )
        counts = entry["tokens"]
        amount = sum(counts[k] * rate for k, rate in RATE_NANOS.items())
        if type(r["spent"]) is not int or amount != r["spent"]:
            raise ValueError("Receipt does not match standard rates")
        spent += amount
        reasoning = u.get("reasoning_tokens")
        if reasoning is not None and (
            type(reasoning) is not int or not 0 <= reasoning <= counts["output"]
        ):
            raise ValueError("Invalid reasoning count")
        # Missing detail leaves both parts unknown. Output is always charged exactly once.
        counts["reasoning"] = reasoning
        counts["visible"] = None if reasoning is None else counts["output"] - reasoning
        phase = {"geometry_review": "review", "repair": "repair"}.get(step.split(".")[0])
        tool = (r.get("result") or {}).get("name")
        calls.append(
            {
                "step": step,
                "phase": phase or PHASE.get(tool, "unclassified"),
                "state": r["state"],
                "tokens": counts,
                "usd": entry["usd"],
                "total": amount / USD,
            }
        )
    if not calls:
        raise ValueError("No paid receipts")
    return {"calls": calls, "total": spent / USD}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", type=Path, help="One job's calls.json")
    print(json.dumps(ledger(json.loads(p.parse_args().receipts.read_bytes())), indent=2))
