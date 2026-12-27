"""Verify the public paired results without requiring any private maps or receipts."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import pytest

from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
REPORT = EVAL / "reports/sol-a28-a29.json"
PRIOR = EVAL / "reports/sol-a23-a27.json"


def test_reliability_results_match_their_snapshots():
    report = json.loads(REPORT.read_bytes())
    index = {
        r["name"]: r["source_only"]["workflow"]
        for r in json.loads((EVAL / "versions.json").read_bytes())
        if "source_only" in r
    }
    assert report["workflow"] == index["A29.3"]
    assert report["cold_start_patch"]["workflow"] == index["A29.3.1"]
    final = report["local_wall_patch"]
    assert final["workflow"] == index["A29.4"]
    data = report["paired_measurements"]
    assert digest(PRIOR) == data["binding_a27"]
    old = json.loads(PRIOR.read_bytes())
    assert data["reference"] == old["protocol"]["reference"]
    for name, expected in data["scorers"].items():
        assert digest(ROOT / "scripts" / f"{name}.py") == expected
    grouped = defaultdict(list)
    for row in data["rows"]:
        item = dict(zip(data["case_fields"], row, strict=True))
        grouped[item["cohort"]].append(item)
        for v in ("A27", "A29.3", "A29.4"):
            item[v] = dict(zip(data["arm_fields"], item[v], strict=True))
        assert item["matching_signatures"]
        assert bool(item["unchanged_mask"]) == (item["edit_n"] == 0)
        assert bool(item["edit_n"]) == bool(item["local_px"])
        if item["unchanged_mask"]:
            assert item["A29.3"] == item["A29.4"]
        assert item["A29.3"]["review_usd"] == item["A29.4"]["review_usd"]
        if item["route"] == "withheld-review":
            assert item["A29.4"]["review_usd"] is None and not item["edit_n"]
            assert item["local_s"] == 0
    assert set(grouped) == set(old["groups"])
    for split, rows in grouped.items():
        g = old["groups"][split]
        for item, case in zip(rows, g["cases"], strict=True):
            before = dict(zip(g["fields"], case["A27"]["values"], strict=True))
            if split in ("reg", "dev"):
                for key in ("f1", "miss", "extra", "roads", "covered", "hard_n"):
                    assert before[key] == item["A27"][key]
            elif split == "legacy":
                assert item["A29.4"]["f1"] is None
            if "hits" in before:
                assert before["hits"] == item["A27"]["building_hits"]
                assert before["boxes"] == item["A27"]["buildings"]
        if split not in ("reg", "dev"):
            continue
        cohort = "v1_regression" if split == "reg" else "v1_development"
        for kind in ("complete", "optional_unavailable"):
            subset = [
                q
                for q in rows
                if (q["route"] == "withheld-review") == (kind == "optional_unavailable")
            ]
            for name in ("A27", "A29.3", "A29.4"):
                source = final if name == "A29.4" else report
                metrics = source[kind][cohort][name]
                scored = [q[name]["f1"] for q in subset if q[name]["f1"] is not None]
                assert metrics["n"] == len(subset) and metrics["with_f1"] == len(scored)
                assert metrics["f1"] == pytest.approx(fmean(scored), abs=1e-9)
                for key in (
                    "building_hits",
                    "buildings",
                    "covered",
                    "roads",
                    "hard_hits",
                    "hard_n",
                ):
                    assert sum(q[name][key] for q in subset) == metrics[key]
        for side, arm in (("old", "A27"), ("current", "A29.3")):
            result = report["candidate_reach"]["regression" if split == "reg" else "dev"][arm]
            reached = sum(q[side + "_hit"] for q in rows)
            missed = sum(q["a17_missed_weight"] for q in rows)
            assert reached / missed == pytest.approx(result["candidate_reach"], abs=1e-9)
    total = [r for g in grouped.values() for r in g]
    assert Counter(r["route"] for r in total) == report["offline"]["outcome"]
    assert sum(r["edit_n"] for r in total) == final["checked_against_A29_3"]["edits"]
    assert sum(r["local_px"] for r in total) == final["checked_against_A29_3"]["local_px"]
    assert sum(v["requests"] for v in report["paid_steps"].values()) == 5
    assert sum(v["usd"] for v in report["paid_steps"].values()) == pytest.approx(0.042002)
