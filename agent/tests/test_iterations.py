"""Recalculate paired metrics and selection from the published anonymous cases."""

import json
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

from scripts.grade_reference import V1_SHA256
from streetops.config import EFFORT, MODEL
from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
MEANS = {"f1", "iou", "extra", "miss", "f1full", "f1m3", "f1m5", "seconds"}


@pytest.fixture(scope="module")
def report():
    return json.loads((EVAL / "reports/sol-a13-a17.json").read_bytes())


def test_evidence_bound_to_code_and_precedes_validation(report):
    versions = {v["name"]: v for v in json.loads((EVAL / "versions.json").read_bytes())}
    assert (report["model"], report["effort"]) == (MODEL, EFFORT)
    assert report["prior_evidence"] == digest(EVAL / "reports/sol-a10-a12.json")
    p = report["protocol"]
    assert p["reference"] == V1_SHA256
    assert p["grader"] == digest(ROOT / "scripts/grade_exits.py")
    when = datetime.fromisoformat
    assert (
        when(p["start"])
        < when(p["probes"])
        < when(p["frozen"])
        < when(p["diagnostic"])
        < when(p["release"])
    )
    assert report["method"]["tolerance_px"] == 15
    previous = p["start"]
    for i, v in enumerate(report["versions"], 13):
        assert v["name"] == f"A{i:02d}"
        item = versions[v["name"]]
        assert item["commit"] == v["commit"]
        assert item["source_only"] == dict(model=MODEL, effort=EFFORT, workflow=v["workflow"])
        assert when(previous) < when(v["predeclared"]) < when(v["dev_score"]) < when(p["frozen"])
        assert when(v["predeclared"]) < when(v["at"]) < when(p["frozen"])
        previous = v["dev_score"]
    assert len(report["versions"]) == 5


@pytest.mark.parametrize(
    "split,n,versions",
    [
        ("dev", 10, ["A08", "A13", "A14", "A15", "A16", "A17"]),
        ("reg", 14, ["A08", "A14", "A17"]),
        ("legacy", 2, ["A08", "A17"]),
        ("new", 5, ["A08", "A17"]),
    ],
)
def test_reconstruct_counts_and_paired_results(report, split, n, versions):
    g = report["groups"][split]
    assert len(g["cases"]) == n == g["n"]
    assert all(list(c) == versions for c in g["cases"])
    for arm in versions:
        t = g["values"][arm]
        rows = [c[arm] for c in g["cases"]]
        assert ("f1" in t) == (split != "new")
        assert ("links" in t) == (split != "legacy")
        assert ("segments" in t) == (split in ("dev", "reg"))
        for k in t:
            if k in ("p50", "p95", "scored"):
                continue
            values = [r[k] for r in rows if r[k] is not None]
            assert t[k] == pytest.approx(mean(values) if k in MEANS else sum(values))
        if "f1" in t:
            assert t["scored"] == sum(c["f1"] is not None for c in rows)
            assert t["ref5"] <= t["ref3"] <= t["ref"]
        if arm == "A08":
            continue
        for field, pair in g["paired"][arm].items():
            diff = np.array(
                [c[arm][field] - c["A08"][field] for c in g["cases"] if c["A08"][field] is not None]
            )
            assert pair["delta"] == pytest.approx(diff.mean())
            assert (pair["higher"], pair["same"], pair["lower"]) == (
                (diff > 0).sum(),
                (diff == 0).sum(),
                (diff < 0).sum(),
            )
            if len(diff) < 5:
                assert pair["ci"] is None
            else:
                draws = np.random.default_rng(13417).choice(diff, (20000, len(diff))).mean(axis=1)
                assert pair["ci"] == pytest.approx(np.quantile(draws, [0.025, 0.975]))
        for k, m in g["changes"][arm].items():
            for side in ("gained", "lost"):
                assert m[side] == sum(r.get("changes", {}).get(k, {}).get(side, 0) for r in rows)
            assert t[k] - g["values"]["A08"][k] == m["gained"] - m["lost"]
        for c in g["cases"]:
            a, b = c[arm], c["A08"]
            if "f1" in t:
                for key, metric in [("lost", "lost"), ("extra", "spill")]:
                    assert a[metric] - b[metric] == a[key + "_new"] - a[key + "_fixed"]
            if arm in ("A13", "A14"):
                assert not a["paid"] and not a["fresh"]
                assert a["usd"] == b["usd"] and a["tokens_out"] == b["tokens_out"]
            if arm in ("A15", "A17"):
                assert a["fresh"] == a["focus"] <= 1
                assert a["usd"] == pytest.approx(a["paid"] + b["usd"])
                assert a["output_trace"] == b["output_trace"]


def test_development_selection_and_incremental_billing(report):
    groups = report["groups"]
    arms = groups["dev"]["values"]
    a = arms["A08"]
    assert a["scored"] == 9 and a["segments"] == 125 and a["boxes"] == 262
    assert a["corridors"] == 82
    eligible = []
    for key, s in report["selection"].items():
        t = arms[key]
        assert s["tests"] == dict(
            f1=t["f1"] > a["f1"],
            roads=t["covered"] >= a["covered"],
            severe=t["severe"] <= a["severe"],
            hits=t["hits"] <= a["hits"],
            links=t["links"] >= a["links"],
            empty=t["blank"] <= a["blank"],
            cost=t["usd"] <= 1.15 * a["usd"],
        )
        assert s["eligible"] == all(s["tests"].values())
        if s["eligible"]:
            eligible.append(key)
    assert set(report["selection"]) == set(arms) - {"A08"}
    assert not report["exploratory"]
    assert (
        max(eligible, key=lambda k: (arms[k]["f1"], -arms[k]["usd"], -arms[k]["seconds"]))
        == report["chosen"]
        == "A17"
    )
    assert not report["selection"]["A16"]["tests"]["links"]
    rows = [q for group in groups.values() for q in group["values"].values()]
    assert sum(q["paid"] for q in rows) == pytest.approx(report["cost"]["debited"])
    assert sum(q["fresh"] for q in rows) == report["cost"]["requests"]
    assert not report["cost"]["pending"]
    probes = groups["new"]["values"]["A08"]
    assert (probes["corridors"], probes["boxes"], probes["negatives"]) == (45, 158, 16)


@pytest.mark.parametrize("split,old_split", [("dev", "development"), ("reg", "holdout")])
def test_same_control_and_preexisting_checks(report, split, old_split):
    prior = json.loads((EVAL / "reports/sol-a10-a12.json").read_bytes())
    assert report["method"]["prior_arms"]["A08"] == prior["arms"]["A08"]
    assert report["protocol"]["reference"] == prior["reference_sha256"]
    rows = report["groups"][split]["cases"]
    for current, stored in zip(rows, prior[old_split]["cases"], strict=True):
        a = current["A08"]
        b = stored["arms"]["A08"]
        for field in ("f1", "iou", "miss", "extra"):
            if a[field] is None:
                assert b[field] is None
            else:
                assert abs(a[field] - b[field]) < 1e-9
        assert a["covered"] == b["passed"]
        assert a["links"] == b["passed_links"]
        assert a["hits"] == b["building_hits"]
        assert a["severe"] == b["severe"]
        assert a["usd"] == b["first_usd"]
        assert a["seconds"] == pytest.approx(b["first_s"], abs=0.001)
        assert [a["tokens_in"], a["tokens_out"]] == b["tokens"]
        assert not a["paid"] and not a["fresh"]
        assert a["corridors"] == stored["links"] and a["boxes"] == stored["building_boxes"]
        assert a["supp_boxes"] == stored["screen_boxes"]


@pytest.mark.parametrize("split", ["dev", "reg"])
def test_local_opportunities_are_separate_from_accepted_changes(report, split):
    audit = report["routing_audit"][split]
    rows = audit["roads"]
    a = report["groups"][split]["values"]["A14"]
    b = report["groups"][split]["values"]["A17"]
    assert len(rows) == a["segments"] - a["covered"]
    assert sum(r["a14"] < 0.10 for r in rows) == a["severe"]
    assert audit["targets"]["accepted"] == b["accept"]
    assert b["accept"] <= sum(audit["targets"].values()) <= 3 * b["focus"]
    for r in rows:
        assert 0 <= r["in_anchor"] <= r["in_crop"] <= r["missed"]
        assert bool(r["outcomes"]) == bool(r["in_anchor"])
        assert 0 <= r["a14"] < 0.9
        assert 0 <= r["a17"] <= 1
    for threshold, key in [(0.9, "below90"), (0.10, "below10")]:
        q = [r for r in rows if r["a14"] < threshold]
        assert audit[key] == {
            "segments": len(q),
            "visible": sum(r["in_crop"] > 0 for r in q),
            "mostly_visible": sum(r["in_crop"] * 2 >= r["missed"] for r in q),
            "near": sum(r["in_anchor"] > 0 for r in q),
            "near_accepted": sum("accepted" in r["outcomes"] for r in q),
            "improved": sum(r["a17"] > r["a14"] for r in q),
            "qualified": sum(r["a17"] >= 0.90 for r in q),
            "escaped_severe": sum(r["a14"] < 0.1 <= r["a17"] for r in q),
        }


def test_largest_effect_and_external_abstention(report):
    groups = report["groups"]
    pairs = groups["reg"]["cases"]
    diffs = [p["A17"]["f1"] - p["A08"]["f1"] for p in pairs]
    assert max(diffs) / sum(diffs) == pytest.approx(0.95479837)
    assert (sum(diffs) - max(diffs)) / (len(pairs) - 1) == pytest.approx(0.0001553495)
    for p, d in zip(pairs, diffs, strict=True):
        if d != max(diffs):
            assert p["A17"]["f1"] == p["A14"]["f1"]
            assert not p["A17"]["accept"]
    for name in ["legacy", "new"]:
        assert not groups[name]["values"]["A17"]["different"]
        assert not groups[name]["values"]["A17"]["accept"]


def test_previous_candidate_is_a_separate_regression_comparison(report):
    old = json.loads((EVAL / "reports/sol-a10-a12.json").read_bytes())["holdout"]
    new = report["groups"]["reg"]
    differences = np.array(
        [
            curr["A17"]["f1"] - prev["arms"]["A12"]["f1"]
            for prev, curr in zip(old["cases"], new["cases"], strict=True)
        ]
    )
    assert (
        (differences > 1e-9).sum(),
        (abs(differences) <= 1e-9).sum(),
        (differences < -1e-9).sum(),
    ) == (8, 1, 5)
    assert differences.mean() == pytest.approx(0.0051446967, abs=1e-9)
    draws = np.random.default_rng(13417).choice(differences, (20000, len(differences))).mean(axis=1)
    assert np.quantile(draws, [0.025, 0.975]) == pytest.approx([-0.00163773, 0.01393696], abs=1e-8)
    a = old["primary"]["A12"]
    b = new["values"]["A17"]
    assert (a["hits"], b["hits"]) == (0, 3)
    assert (a["severe"], b["severe"]) == (7, 8)
    assert (a["covered"], b["covered"]) == (189, 194)
    assert round((b["usd"] / a["usd"] - 1) * 100, 2) == 17.04
