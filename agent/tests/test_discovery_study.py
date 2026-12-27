"""Recompute candidate coverage, paired outcomes and the locked decision from anonymous rows."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

from scripts.grade_reference import V1_SHA256
from streetops.config import EFFORT, MODEL
from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
SIZES = dict(dev=10, reg=14, legacy=2, new=5, fresh=3, unseen=3)
ARMS = [f"A{k}" for k in range(23, 28)]
RATES = {"f1", "iou", "miss", "extra", "seconds", "f1m3", "f1m5", "f1v1"}


@pytest.fixture(scope="module")
def study():
    return json.loads((EVAL / "reports/sol-a23-a27.json").read_bytes())


def extract(g, arm):
    for row in g["cases"]:
        yield dict(zip(g["fields"], row[arm]["values"], strict=True))


def test_no_changes_of_reference_or_posthoc_reordering(study):
    assert (study["baseline"], study["model"], study["effort"]) == ("A14", MODEL, EFFORT)
    assert study["prior_evidence"] == digest(EVAL / "reports/sol-a18-a22.json")
    p = study["protocol"]
    assert p["reference"] == V1_SHA256
    for label, source in [
        ("opportunity", "proposal_coverage"),
        ("interior_grader", "score_interior"),
        ("exit_match", "grade_exits"),
    ]:
        assert digest(ROOT / "scripts" / f"{source}.py") == p[label]
    latest = p["start"]
    registry = {q["name"]: q for q in json.loads((EVAL / "versions.json").read_bytes())}
    for a, v in zip(ARMS, study["versions"], strict=True):
        assert v["version"] == a and v["commit"] == registry[a]["commit"]
        assert v["workflow"] == registry[a]["source_only"]["workflow"]
        assert latest < v["time"] < v["pinned"] < v["dev_score"] < p["frozen"]
        latest = v["dev_score"]
    assert p["probes"] < p["frozen"] < p["release"]
    assert set(study["groups"]) == set(SIZES)
    smoke = study["smoke"]
    assert smoke["workflow"] == registry["A27"]["source_only"]["workflow"]
    assert smoke["concurrent_submissions"] == 4 and smoke["unique_jobs"] == smoke["attempts"] == 1
    assert smoke["api_requests"] == 0 and smoke["verified_revision"] == 1
    drill = study["drill"]
    assert drill["workflow"] == registry["A27"]["source_only"]["workflow"]
    assert drill["attempts"] == 2 and drill["drafts"] == drill["expired"] == 1
    assert not (drill["approved"] or drill["new_inferences"] or drill["new_reservations"])
    assert drill["reused"] == 2 * len(drill["steps"]) == 8
    assert {"mask.png", "inventory.json", "labelme.json", "review.json"}.issubset(
        drill["identical_files"]
    )
    assert not study["exploratory"]
    assert study["compare"] == ["A25", "A23", "A27"]


def test_totals_and_ledger(study):
    observed = []
    for name, g in study["groups"].items():
        assert SIZES[name] == g["count"] == len(g["cases"])
        base = {"A14", "A17"} if name == "unseen" else {"A12", "A14", "A17", "A22"}
        expected = base.union(ARMS if name == "dev" else study["compare"])
        assert set(g["values"]) == expected and all(set(c) == expected for c in g["cases"])
        assert len(set(g["fields"])) == len(g["fields"])
        for a, z in g["values"].items():
            data = list(extract(g, a))
            observed += data
            assert ("f1" in z) == (name in ("dev", "reg", "legacy"))
            assert ("covered" in z) == (name in ("dev", "reg"))
            assert all(
                0 <= v["fresh"] <= v["calls"] and 0 <= v["paid"] <= v["usd"] and v["seconds"] > 0
                for v in data
            )
            for k in g["fields"]:
                nums = [v[k] for v in data if v[k] is not None]
                value = mean(nums) if nums and k in RATES else sum(nums)
                assert z[k] == pytest.approx(value)
            assert z["per_sheet"] == pytest.approx(z["usd"] / len(data))
            for k, pct in [("p50", 50), ("p95", 95)]:
                assert z[k] == pytest.approx(np.percentile([v["seconds"] for v in data], pct))
            if "positive" in z:
                assert z["positive"] == sum(v["f1"] is not None for v in data)
            if a in g["activity"]:
                edits = [row[a]["edits"] for row in g["cases"]]
                assert list(map(sum, zip(*edits, strict=True))) == [
                    z["rings"],
                    z["accept"],
                    z["cuts"],
                ]
                assert sum(g["activity"][a]["added"].values()) == z["rings"]
                assert g["activity"][a]["removed"].get("applied", 0) == z["cuts"]
    assert len(observed) == 273
    assert sum(v["fresh"] for v in observed) == study["cost"]["requests"]
    assert sum(round(v["paid"] * 1e9) for v in observed) == round(study["cost"]["debited"] * 1e9)


def test_all_rings_share_the_same_original_misses(study):
    for group, g in study["groups"].items():
        if group not in {"dev", "reg", "legacy"}:
            assert not g["candidates"]
            continue
        keys = g["opportunity_fields"]
        for a, v in g["candidates"].items():
            assert a == "A17" or a in ARMS
            assert v["total"] == g["candidates"]["A17"]["total"]
            sums = [
                sum(col) for col in zip(*(row[a]["candidate"] for row in g["cases"]), strict=True)
            ]
            for k, total in zip(keys, sums, strict=True):
                assert v[k] == pytest.approx(total)
            assert v["near_full"] <= v["half"] <= v["touched"] <= v["weak"]
            assert 0 <= v["accepted"] <= v["matched"] <= min(v["new"], v["total"]) + 1e-6
            assert 0 <= v["risk"] <= v["new"] - v["matched"] + 1e-6
            assert v["count"] == g["values"][a]["rings"]
            for key, x, y in [
                ("recall", v["matched"], v["total"]),
                ("precision", v["matched"], v["new"]),
                ("f1", 2 * v["matched"], v["new"] + v["total"]),
            ]:
                assert v[key] == (pytest.approx(x / y) if y else None)
            f = g["flow"][a]
            assert f["passed"] == pytest.approx(v["accepted"])
            assert f["not_passed"] + f["passed"] == pytest.approx(v["matched"])
            assert f["no_proposal"] + v["matched"] == pytest.approx(v["total"])
            assert f["core_accept"] <= f["core_hit"] <= min(f["core_missing"], f["core_new"])
            assert f["core_recall"] == (
                pytest.approx(f["core_hit"] / f["core_missing"]) if f["core_missing"] else None
            )
    dev = study["groups"]["dev"]
    assert (
        dev["candidates"]["A26"]["matched"] == dev["candidates"]["A27"]["matched"]
        and dev["candidates"]["A26"]["new"] == dev["candidates"]["A27"]["new"]
    )
    assert dev["flow"]["A27"]["core_accept"] == dev["flow"]["A17"]["core_accept"]
    assert dev["flow"]["A27"]["core_hit"] > dev["flow"]["A17"]["core_hit"]


def test_development_order_is_not_chosen_by_validation_f1(study):
    g = study["groups"]["dev"]
    ref = g["values"]["A14"]
    candidates = []
    for a in ARMS:
        z = g["values"][a]
        op = g["candidates"][a]
        criteria = dict(
            fixed=not any(q[a]["flip"]["hits"]["up"] for q in g["cases"]),
            hard=z["hard"] <= ref["hard"],
            links=z["links"] >= ref["links"],
            severe=z["severe"] <= ref["severe"],
            blank=z["empty"] <= ref["empty"],
            covered=z["covered"] >= ref["covered"] - 1,
            f1=z["f1"] > ref["f1"],
            usd=z["usd"] <= 1.22 * ref["usd"],
            seconds=z["seconds"] <= 1.30 * ref["seconds"],
            candidate=op["half"] > 0,
        )
        passed = all(criteria.values())
        assert study["selection"][a] == dict(tests=criteria, eligible=passed)
        if passed:
            order = (
                -z["severe"],
                z["links"],
                z["covered"],
                z["f1"],
                op["half"],
                op["f1"] or 0,
                -z["usd"],
                -z["seconds"],
                -int(a[1:]),
            )
            candidates.append((order, a))
    assert max(candidates)[1] == study["chosen"] == "A25"
    controls = [v["version"] for v in study["versions"] if v["base"] == "A14" and not v["allowed"]]
    assert controls == [study["control"]] == ["A23"]


def test_paired_deltas_and_sensitivity(study):
    for group in study["groups"].values():
        for parent, choices in group["paired"].items():
            for a, q in choices.items():
                for k, t in q["flips"].items():
                    assert t["up"] - t["down"] == group["values"][a][k] - group["values"][parent][k]
                    if parent == "A14":
                        for sign in ("up", "down"):
                            assert t[sign] == sum(row[a]["flip"][k][sign] for row in group["cases"])
                for k, m in q["effects"].items():
                    data = [
                        v[k] - u[k]
                        for v, u in zip(extract(group, a), extract(group, parent), strict=True)
                        if v[k] is not None and u[k] is not None
                    ]
                    assert m["n"] == len(data)
                    assert m["higher"] == sum(t > 0 for t in data)
                    assert m["lower"] == sum(t < 0 for t in data)
                    assert m["same"] == data.count(0)
                    assert m["delta"] == pytest.approx(mean(data))
                    if len(data) < 5:
                        assert m["ci"] is None
                    else:
                        samples = np.random.default_rng(2327).choice(
                            data, (20000, len(data)), replace=True
                        )
                        assert m["ci"] == pytest.approx(
                            np.quantile(samples.mean(axis=1), [0.025, 0.975])
                        )
    h = study["history"]["reg"]
    assert h["same"] == 13 and h["applied"] == 1 and h["skip_biggest"] == 0
    assert h["area"] == pytest.approx(study["groups"]["reg"]["candidates"]["A17"]["recall"])
    assert h["window"] > h["area"]


def test_old_baselines_unchanged_under_the_same_exit_and_interior_graders(study):
    prior = json.loads((EVAL / "reports/sol-a18-a22.json").read_bytes())
    for name, old in prior["groups"].items():
        group = study["groups"][name]
        for a in old["values"].keys() & group["values"].keys():
            for u, row in zip(extract(group, a), old["cases"], strict=True):
                original = dict(zip(old["fields"], row[a], strict=True))
                for k in u.keys() - {"paid", "fresh"}:
                    assert u[k] == original[k], (name, a, k)
                assert u["paid"] == u["fresh"] == 0
    hist = study["history"]["reg"]
    reg = study["groups"]["reg"]["values"]
    for a in ["A12", "A14", "A17", "A22"]:
        assert hist[a] == pytest.approx([reg[a][k] for k in ("f1", "f1v1", "f1m3", "f1m5")])
    assert hist["earlier_points"] == pytest.approx(100 * (reg["A14"]["f1"] - reg["A22"]["f1"]))
    assert hist["gain_points"][0] + hist["earlier_points"] == pytest.approx(hist["delta_points"])


def test_proposal_gain_survives_removing_a_sheet_only_where_measured(study):
    for group in study["groups"].values():
        if not group.get("spread"):
            continue
        fields = group["opportunity_fields"]
        for arm, spread in group["spread"].items():
            for attr, component in (("matched", "proposed"), ("accepted", "used")):
                m = fields.index(attr)
                t = fields.index("total")
                vals = [
                    (r[arm]["candidate"][m] - r["A17"]["candidate"][m], r["A17"]["candidate"][t])
                    for r in group["cases"]
                    if r["A17"]["candidate"][t]
                ]
                if not vals:
                    assert spread is None
                    continue
                s = spread[component]
                assert s["higher"] + s["same"] + s["lower"] == spread["n"] == len(vals)
                num, den = map(sum, zip(*vals, strict=True))
                assert s["pooled"] == pytest.approx(num / den)
                assert s["macro"] == pytest.approx(mean(x / y for x, y in vals))
                omitted = [(num - x) / (den - y) for x, y in vals if den > y]
                if omitted:
                    assert s["leave_one_out"] == pytest.approx([min(omitted), max(omitted)])
                else:
                    assert s["leave_one_out"] is None
                absolute = [abs(x) for x, _ in vals]
                if sum(absolute):
                    assert s["largest_fraction"] == pytest.approx(max(absolute) / sum(absolute))
                else:
                    assert s["largest_fraction"] is None
