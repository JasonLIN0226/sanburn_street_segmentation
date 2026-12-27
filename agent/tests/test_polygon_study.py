"""Reconstruct the five-way decision and paired comparisons without access to maps."""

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
SCENARIOS = dict(dev=10, reg=14, legacy=2, new=5, fresh=3)
MEAN_FIELDS = {"seconds", "miss", "extra", "f1", "iou", "f1v1", "f1m3", "f1m5"}


@pytest.fixture(scope="module")
def study():
    return json.loads((EVAL / "reports/sol-a18-a22.json").read_bytes())


def test_protocol(study):
    assert (study["model"], study["effort"], study["baseline"]) == (MODEL, EFFORT, "A12")
    assert study["prior_evidence"] == digest(EVAL / "reports/sol-a13-a17.json")
    protocol = study["protocol"]
    assert protocol["reference"] == V1_SHA256
    assert protocol["exit_match"] == digest(ROOT / "scripts/grade_exits.py")
    assert protocol["interior_grader"] == digest(ROOT / "scripts/score_interior.py")
    assert study["method"]["weight_margin"] == 0.05
    assert study["method"]["tolerance_px"] == 15
    parse = datetime.fromisoformat
    last = parse(protocol["start"])
    frozen = parse(protocol["frozen"])
    assert last < parse(protocol["probes"]) < frozen < parse(protocol["release"])
    entries = {v["name"]: v for v in json.loads((EVAL / "versions.json").read_bytes())}
    for i, v in enumerate(study["versions"], 18):
        assert v["version"] == f"A{i}"
        meta = entries[v["version"]]
        assert v["commit"] == meta["commit"]
        assert meta["source_only"] == dict(model=MODEL, effort=EFFORT, workflow=v["workflow"])
        assert last < parse(v["time"]) < parse(v["pinned"]) < parse(v["dev_score"]) < frozen
        last = parse(v["dev_score"])
        assert v["base"] == "A12"
        assert v["allowed"] == ([] if i <= 19 else ["repair"])
    assert len(study["versions"]) == 5
    route = study["route_check"]
    assert route["routing_only"] and route["tiles"] == 16 and not route["scored"]
    assert not route["paid"] and len(route["steps"]) == 5
    assert set(study["groups"]) == set(SCENARIOS)


def decode(group):
    fields = group["fields"]
    assert len(set(fields)) == len(fields)
    return [
        {a: dict(zip(fields, row, strict=True)) for a, row in case.items()}
        for case in group["cases"]
    ]


def test_charges_and_coverage(study):
    rows = []
    for group in study["groups"].values():
        rows.extend(r for c in decode(group) for r in c.values())
    assert len(rows) == 197
    assert sum(r["fresh"] for r in rows) == study["cost"]["requests"]
    assert sum(round(r["paid"] * 1e9) for r in rows) == round(study["cost"]["debited"] * 1e9)
    for r in rows:
        assert 0 <= r["fresh"] <= r["calls"] and 0 <= r["paid"] <= r["usd"]
        assert r["seconds"] > 0 and r["n_add"] + r["n_remove"] <= 16
        assert r["n_add"] * 64 <= r["px_add"] and r["n_remove"] * 64 <= r["px_remove"]
        assert 0 <= r["yes"] + r["uncertain"] + r["invalid"] <= r["votes"] <= 6


def test_predeclared_order(study):
    dev = study["groups"]["dev"]
    a = dev["values"]["A12"]
    candidates = []
    for v in study["versions"]:
        arm = v["version"]
        b = dev["values"][arm]
        ok = dict(
            building=sum(t[arm]["flip"]["hits"]["up"] for t in decode(dev)) == 0,
            difficult=b["hard"] <= a["hard"],
            roads=b["covered"] >= a["covered"],
            severe=b["severe"] <= a["severe"],
            links=b["links"] >= a["links"],
            blank=b["empty"] <= a["empty"],
            cost=b["usd"] <= 1.15 * a["usd"],
            time=b["seconds"] <= 1.20 * a["seconds"],
            gain=b["f1"] > a["f1"] or b["street"] > a["street"],
            area=b["f1"] >= a["f1"] - 0.001,
            mean=b["street"] >= a["street"] - 0.001,
        )
        eligible = all(ok.values())
        assert study["selection"][arm] == dict(tests=ok, eligible=eligible)
        if eligible:
            order = (
                b["links"],
                -b["severe"],
                b["covered"],
                b["street"],
                b["f1"],
                -b["usd"],
                -b["seconds"],
                -int(arm[1:]),
            )
            candidates.append((order, arm, v["allowed"]))
    assert candidates and not study["exploratory"]
    assert max(candidates)[1] == study["chosen"] == "A22"
    assert max(r for r in candidates if not r[2])[1] == "A19"
    assert study["compare"] == ["A22", "A19"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_matched_outcomes(study, name):
    group = study["groups"][name]
    cases = decode(group)
    assert len(cases) == group["count"] == SCENARIOS[name]
    versions = {"A12", "A14", "A19", "A22"}
    if name != "fresh":
        versions.add("A17")
    if name == "dev":
        versions.update({"A18", "A20", "A21"})
    assert set(group["values"]) == versions
    assert all(set(c) == versions for c in cases)
    assert ("f1" in group["fields"]) == (name not in {"new", "fresh"})
    assert ("roads" in group["fields"]) == (name in {"dev", "reg"})
    assert ("links" in group["fields"]) == (name != "legacy")
    for a, b in group["values"].items():
        rows = [c[a] for c in cases]
        for key in set(group["fields"]) - {"flip"}:
            v = [r[key] for r in rows if r[key] is not None]
            expected = mean(v) if key in MEAN_FIELDS and v else sum(v)
            assert b[key] == pytest.approx(expected, abs=1e-9)
        assert b["per_sheet"] == pytest.approx(b["usd"] / len(rows))
        p = np.quantile([v["seconds"] for v in rows], [0.5, 0.95])
        assert [b["p50"], b["p95"]] == pytest.approx(p)
        if "f1" in b:
            assert b["positive"] == sum(v["f1"] is not None for v in rows)
        if "street" in b:
            assert b["street"] == pytest.approx(b["road_sum"] / b["roads"])
        for z, c in zip(rows, cases, strict=True):
            for k, v in z["flip"].items():
                assert v["up"] - v["down"] == z[k] - c["A12"][k]
            if a in {"A18", "A19"}:
                assert z["usd"] == c["A12"]["usd"] and not z["paid"]
            if z.get("f1") is not None:
                recall = 1 - z["miss"]
                precision = 1 - z["extra"] if z["extra"] is not None else 0
                score = 2 * recall * precision / (recall + precision) if recall and precision else 0
                assert score == pytest.approx(z["f1"])
    assert set(group["vs_a22"]) == versions & {"A12", "A14", "A17", "A19"}
    for other, pairs in group["vs_a22"].items():
        for k, v in pairs["flips"].items():
            assert v["up"] - v["down"] == group["values"]["A22"][k] - group["values"][other][k]
            if other == "A12":
                for direction in ("up", "down"):
                    assert sum(c["A22"]["flip"][k][direction] for c in cases) == v[direction]
        for k, v in pairs["effects"].items():
            diffs = np.asarray(
                [
                    s["A22"][k] - s[other][k]
                    for s in cases
                    if s["A22"][k] is not None and s[other][k] is not None
                ]
            )
            assert v["n"] == len(diffs)
            assert v["higher"] == int((diffs > 0).sum())
            assert v["lower"] == int((diffs < 0).sum())
            assert v["same"] == int((diffs == 0).sum())
            assert v["delta"] == pytest.approx(float(diffs.mean()))
            if len(diffs) >= 5:
                samples = np.random.default_rng(1822).choice(
                    diffs, (20000, len(diffs)), replace=True
                )
                assert v["ci"] == pytest.approx(np.quantile(samples.mean(axis=1), [0.025, 0.975]))
            else:
                assert v["ci"] is None


@pytest.mark.parametrize("name", SCENARIOS)
def test_remaining_proposal_and_geometry_diagnostics(study, name):
    data = study["groups"][name]
    origin = data["origin"]
    assert 0 <= origin["identical"] <= data["count"]
    if name in ("new", "fresh"):
        assert "residual" not in data and set(origin) == {"identical"}
        return
    for key in ("lost", "spill"):
        if key in origin:
            row = origin[key]
            assert 0 <= row["a12_same"] <= row["total"]
            for version in ("A14", "A22"):
                assert 0 <= row[version + "_cut"] <= row[version + "_pre"] <= row["total"]
    residual = data["residual"]
    for op in ("add", "remove"):
        q = residual[op]
        assert 0 <= q["applied"] <= q["within"] <= q["total"]
        assert 0 <= q["a12_ok"] <= q["total"]
        assert 0 <= q["a14_ok_no_option"] <= q["a14_ok"] <= q["total"]
        assert q["a14_ok"] - q["a14_ok_no_option"] <= q["within"] + 1e-6
    if name != "legacy":
        w = residual["weak"]
        r = data["values"]["A22"]
        assert w["count"] == r["roads"] - r["covered"]
        assert w["severe"] == r["severe"]
        assert 0 <= w["severe_without"] <= min(w["severe"], w["without"])
        for key in ("better14", "better12", "without"):
            assert 0 <= w[key] <= w["count"]
