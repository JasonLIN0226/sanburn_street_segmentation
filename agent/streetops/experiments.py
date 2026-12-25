"""Cohort and paired release decisions. Never turn incomplete evidence into a pass."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean

import numpy as np


def repeatability(records, k):
    """One row per attempted run, including failed, cancelled and unscored trials."""
    if k < 1 or type(k) is not int or not records:
        raise ValueError("Predeclare a positive replicate count")
    groups = defaultdict(dict)
    arm = None
    for row in records:
        key = (row["version"], row["mode"], row["policy"], row["budget_usd"])
        if arm is not None and arm != key:
            raise ValueError("Never pool heterogeneous repeats")
        arm = key
        group = groups[row["sheet"]]
        r = row["replicate"]
        if type(r) is not int or r in group or not 1 <= r <= k:
            raise ValueError("Unexpected or duplicate replicate")
        if type(row["pass"]) is not bool:
            raise ValueError("A replicate must be graded")
        group[r] = row["pass"]
    incomplete = [name for name, g in groups.items() if len(g) != k]
    if incomplete:
        return {"k": k, "eligible": False, "incomplete": sorted(incomplete)}
    return {
        "eligible": True,
        "k": k,
        "sheets": len(groups),
        "pass_at_1": mean(g[1] for g in groups.values()),
        "pass_at_k": mean(any(g.values()) for g in groups.values()),
        "pass_power_k": mean(all(g.values()) for g in groups.values()),
        "mean_trial_success": mean(r["pass"] for r in records),
    }


def cluster_delta(rows, *, seed=42, draws=5000, minimum_cities=5):
    """Whole-city resampling, sheet-weighted paired mean. Descriptive below the floor."""
    if not rows or not 1000 <= draws <= 100000:
        raise ValueError("Expected matched cases and 1k–100k draws")
    seen = set()
    groups = defaultdict(list)
    for r in rows:
        if (
            not r["city"]
            or r["sheet"] in seen
            or not all(type(r[k]) in (float, int) and isfinite(r[k]) for k in ("old", "new"))
        ):
            raise ValueError("Each sheet needs one finite pair and a cluster")
        seen.add(r["sheet"])
        groups[r["city"]].append(r["new"] - r["old"])
    c = len(groups)
    result = {
        "sheets": len(rows),
        "cities": c,
        "mean_delta": mean(r["new"] - r["old"] for r in rows),
        "ci95": None,
    }
    if c < max(minimum_cities, 2):
        return result
    rng = np.random.default_rng(seed)
    sums = np.array([sum(groups[k]) for k in sorted(groups)])
    sizes = np.array([len(groups[k]) for k in sorted(groups)])
    if np.any(~np.isfinite(sums)):
        raise ValueError("Non-finite cluster sum")
    values = []
    for start in range(0, draws, 128):
        selected = rng.integers(0, c, (min(128, draws - start), c))
        values.extend(sums[selected].sum(1) / sizes[selected].sum(1))
    return result | {
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "seed": seed,
        "draws": draws,
    }


def validate_split(rows):
    """Forbid leakage across the dev/test split by physical sheet, scan and city/year group."""
    assigned = {}
    counts = Counter()
    for row in rows:
        split = row["split"]
        if split not in ("dev", "test"):
            raise ValueError("Choose dev or test")
        if split == "test" and (
            row["source"] not in {"blind", "adjudicated_empty"} or row.get("used_for_tuning", True)
        ):
            raise ValueError("Test case not independently held out")
        for name in ["sheet", "scan_sha256", "city", "year"]:
            if not row.get(name):
                raise ValueError("Missing split metadata")
        if (row["source"] == "adjudicated_empty" and row.get("empty") is not True) or type(
            row.get("empty")
        ) is not bool:
            raise ValueError("Require a valid reference class for each physical sheet")
        for kind, key in [
            ("sheet", row["sheet"]),
            ("scan", row["scan_sha256"]),
            ("neighborhood", (row["city"].strip().casefold(), str(row["year"]))),
        ]:
            if (kind, key) in assigned:
                if assigned[kind, key] != split:
                    raise ValueError(f"Split overlap by {kind}")
                if kind in ("sheet", "scan"):
                    raise ValueError(f"Duplicate physical {kind} in release evidence")
            assigned[kind, key] = split
        counts[split] += 1
    return dict(counts)


def trial_decision(pair, limits):
    """Quality, cost, and latency gates are non-compensating. None means unmeasured."""

    def delta(name):
        x = pair.get(name)
        if x is None or x.get("new") is None or x.get("old") is None:
            return None
        if any(type(x[k]) not in (float, int) or not isfinite(x[k]) for k in ("new", "old")):
            raise ValueError("Invalid comparison")
        return x["new"] - x["old"]

    def relative(name):
        d = delta(name)
        return d / pair[name]["old"] if d is not None and pair[name]["old"] > 0 else None

    iou = delta("iou")
    bf = delta("boundary_f1_5")
    price = relative("api_usd")
    speed = relative("paired_machine_s")
    q = (
        None
        if iou is None or bf is None
        else iou >= -limits["iou_drop_max"] - 1e-12
        and bf >= -limits["boundary_f1_drop_max"] - 1e-12
    )
    eff = (
        None
        if price is None or speed is None
        else min(price, speed) <= -limits["min_relative_cost_or_latency_gain"] + 1e-12
        and max(price, speed) <= limits["maximum_other_relative_regression"] + 1e-12
    )
    topology = pair.get("no_new_severe_defect")
    gates = [q, eff, topology]
    status = "fail" if False in gates else ("incomplete" if None in gates else "candidate")
    return {
        "status": status,
        "quality": q,
        "efficiency": eff,
        "critical_defects_checked_and_clear": topology,
        "delta_cost_fraction": price,
        "delta_latency_fraction": speed,
    }


def release_evidence(cases, limits, *, blind=False, workstudy=False, min_repeats=0, timing_count=0):
    """Necessary evidence only. A reviewer and a release owner retain final authority."""
    validate_split(cases)
    holdout = [x for x in cases if x["split"] == "test"]
    counts = {
        "heldout_positive": sum(x["source"] == "blind" and not x["empty"] for x in holdout),
        "heldout_empty": sum(x["empty"] for x in holdout),
        "heldout_cities": len({x["city"].casefold().strip() for x in holdout}),
        "timing_cases": timing_count,
        "repeats": min_repeats,
    }
    missing = [k for k, v in counts.items() if v < limits["min_" + k]]
    if limits["needs_blind_reference"] and not blind:
        missing.append("blind_reference")
    if limits["needs_human_workstudy"] and not workstudy:
        missing.append("human_workstudy")
    return {"observed": counts, "missing": missing, "review_eligible": not missing}
