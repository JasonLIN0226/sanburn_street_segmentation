"""Check the paired Initial ablations from anonymous per-call meter data and sealed scores.

No model, GT export, case names, source images, prompts, or provider identifiers.
An inexpensive sheet can never compensate for a new clear major error.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

UNIT = 10**9
# Rates in nanodollars. Standard short-context Sol, 30-minute writes only.
STAGES = ("open", "survey", "detail", "submit", "retry")


def bill(calls):
    """Return paid, same-sheet-only estimated, and stage totals in nanodollars."""
    paid = cold = previous = 0
    stages = dict.fromkeys(STAGES, 0)
    if not calls or calls[-1][0] not in ("submit", "retry"):
        raise ValueError("Expected a complete trace")
    for phase, total, cached, written, visible, reasoning in calls:
        if phase not in stages or any(
            type(value) is not int or value < 0
            for value in (total, cached, written, visible, reasoning)
        ):
            raise ValueError("Unknown stage or malformed usage")
        if total > 272_000 or total - cached - written != 3:
            raise ValueError("Unsupported rate tier or input partition")
        output = 10_000 * (visible + reasoning)
        charge = 6_000 + cached * 100 + written * 2_500 + output
        warm = max(0, min(previous - 3, total - 3))
        cold += 6_000 + warm * 100 + (total - 3 - warm) * 2_500 + output
        paid += charge
        stages[phase] += charge
        previous = total
    return paid, cold, stages


def summarize(rows):
    if not rows:
        raise ValueError("Missing cases")
    total = cold = 0
    stages = dict.fromkeys(STAGES, 0)
    for case in rows.values():
        cost, estimate, steps = bill(case["calls"])
        if cost != case["charged_nanos"]:
            raise ValueError("Receipts do not match the ledger")
        if case["inspected"] is not True or any(
            not 0 <= case[f] <= 1 or not math.isfinite(case[f]) for f in ("main", "interior")
        ):
            raise ValueError("Review incomplete")
        if (
            any(
                type(case[k]) is not int or case[k] < 0
                for k in ("major", "unresolved_major", "passed", "segments", "building_probes")
            )
            or case["passed"] > case["segments"]
            or not 0 < case["elapsed_s"] < math.inf
        ):
            raise ValueError("Invalid counters or duration")
        total += cost
        cold += estimate
        for phase in stages:
            stages[phase] += steps[phase]
    denom = UNIT * len(rows)
    return {
        "paid": total / denom,
        "cold": cold / denom,
        "stage_usd": {k: v / denom for k, v in stages.items()},
        **{f: fmean(v[f] for v in rows.values()) for f in ("main", "interior", "elapsed_s")},
        **{f: sum(v[f] for v in rows.values()) for f in ("building_probes", "passed", "segments")},
    }


def compare(runs):
    """Only a recommendation to replicate is possible on the development sheets."""
    refs = ("NOV", "O0")
    if not all(k in runs for k in refs):
        raise ValueError("Archive and independent contemporaneous control required")
    result = {}
    for name, current in runs.items():
        if current.keys() != runs["NOV"].keys():
            raise ValueError("Require the same paired cohort")
        stats = summarize(current)
        if name in refs:
            result[name] = dict(stats, decision="reference" if name == "NOV" else "control")
            continue
        reasons = []
        for ref in refs:
            prior = runs[ref]
            origin = summarize(prior)
            if any(p["main"] < prior[key]["main"] - 0.0025 for key, p in current.items()):
                reasons.append(f"sheet/{ref}")
            if stats["main"] < origin["main"] - 0.001:
                reasons.append(f"main/{ref}")
            if stats["interior"] < origin["interior"] - 0.0025:
                reasons.append(f"interior/{ref}")
            if stats["cold"] >= origin["cold"]:
                reasons.append(f"cold/{ref}")
            if ref == "O0" and stats["paid"] >= origin["paid"]:
                reasons.append(f"paid/{ref}")
            if any(set(p["boxes"]) - set(prior[key]["boxes"]) for key, p in current.items()):
                reasons.append(f"building_box/{ref}")
        for key, p in current.items():
            if p["major"] or p["unresolved_major"]:
                reasons.append(f"visual/{key}")
        result[name] = dict(stats, reasons=reasons, decision="revert" if reasons else "replicate")
    return result


def recoveries(pairs):
    """Two arms must share the same rejected proposal and matching cached token count.

    Keep these single-turn experiments out of end-to-end means. The private
    evaluator checks the source, request prefix and masks before exporting counts.
    """
    if not pairs:
        raise ValueError("Need complete pairs")
    observations = []
    for pair in pairs:
        full, edit = pair["full"], pair["edit"]
        if not pair["prefix_verified"] or not pair["images"] or not edit["used_delta"]:
            raise ValueError("Unmatched recovery comparison")
        if (
            full["used_delta"]
            or full["call"][2] != edit["call"][2]
            or any(arm["call"][0] != "retry" for arm in (full, edit))
        ):
            raise ValueError("Incompatible retry usage")
        saving = []
        for arm in (full, edit):
            paid, _, _ = bill([arm["call"]])
            if paid != arm["charged_nanos"]:
                raise ValueError("Invalid recovery charge")
            saving.append(paid)
        observations.append(
            {
                "usd": (saving[0] - saving[1]) / UNIT,
                "seconds": full["api_seconds"] - edit["api_seconds"],
                "full_tokens": sum(full["call"][-2:]),
                "edit_tokens": sum(edit["call"][-2:]),
                "errors_unchanged": (
                    pair["different_error_pixels"] == 0
                    and pair["same_crossings"] is True
                    and full["boxes"] == edit["boxes"]
                ),
            }
        )
    return {
        "paired_events": len(pairs),
        "usd_saved_per_event": fmean(q["usd"] for q in observations),
        "api_seconds_saved_per_event": fmean(q["seconds"] for q in observations),
        "output_reduction": 1
        - sum(q["edit_tokens"] for q in observations) / sum(q["full_tokens"] for q in observations),
        "unchanged_error_events": sum(q["errors_unchanged"] for q in observations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    report = json.loads(parser.parse_args().receipts.read_text())
    result = compare(report["runs"])
    for name, fault in report.get("interrupted", {}).items():
        n = len(report["runs"][name])
        stats = result[name]
        stats["including_known_failures"] = stats["paid"] + fault["known_nanos"] / (UNIT * n)
        stats["including_fault_seconds"] = stats["elapsed_s"] + fault["elapsed_s"] / n
        stats["unresolved_hold_total"] = fault["held_nanos"] / UNIT
    if "retry_pairs" in report:
        result["conditional_only"] = recoveries(report["retry_pairs"])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
