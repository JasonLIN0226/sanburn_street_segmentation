"""Check the published A30 totals without scans, model access or reference labels."""

import json
from pathlib import Path
from statistics import mean

import pytest

from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation"
REPORT = json.loads((EVAL / "reports/sol-a30.json").read_bytes())


def test_material_versions_and_scoring_contract():
    versions = {p["name"]: p for p in json.loads((EVAL / "versions.json").read_bytes())}
    for key in ("A29.4.1", "A30"):
        assert REPORT["versions"][key] == versions[key]["source_only"]["workflow"]
    for scorer, stamp in REPORT["scorers"].items():
        assert digest(ROOT / "scripts" / (scorer + ".py")) == stamp
    assert REPORT["timestamps"] == sorted(set(REPORT["timestamps"]))
    assert set(REPORT["labelled"]) == {"development", "validation"}
    assert set(REPORT["independent"]) == {"native", "resized"}
    assert REPORT["incremental_calls"] == 0
    total = sum(
        len(group["pairs"])
        for part in ("labelled", "independent")
        for group in REPORT[part].values()
    )
    assert REPORT["isolation"] == {
        "source_overlap": 0,
        "city_overlap": 0,
        "test_in_past": 0,
        "probes_before_jobs": True,
        "unique_sources": total,
    }


@pytest.mark.parametrize("cohort, size", [("development", 17), ("validation", 7)])
def test_material_paired_counts(cohort, size):
    group = REPORT["labelled"][cohort]
    paired = group["pairs"]
    assert len(paired) == size
    assert group["changed"] == sum(p["changed"] for p in paired)
    for item in paired:
        if item["degraded"]:
            assert not item["changed"]
        if not item["changed"]:
            assert item["old"] == item["new"]
    for name in ("old", "new"):
        rows = [dict(zip(REPORT["fields"], p[name], strict=True)) for p in paired]
        stats = group[name]
        for k, v in stats.items():
            if k in {"f1", "extra", "miss"}:
                values = [r[k] for r in rows if r[k] is not None]
                assert v == pytest.approx(mean(values), abs=1e-10)
            else:
                assert sum(row[k] for row in rows) == v
    for kind, data in group["attribution"].items():
        for level in ("major", "screen"):
            area = group["old"][f"{kind}_{level}_px"]
            assert sum(data[level].values()) == area
        closing = 0
        for name in REPORT["stages"]:
            added, repaired = data["steps"][name]
            closing += added - repaired
            assert closing >= 0
        assert closing == data["final_px"]
        assert closing >= group["old"][f"{kind}_screen_px"]


@pytest.mark.parametrize("cohort, size", [("native", 8), ("resized", 2)])
def test_blind_audit_uses_its_own_denominators(cohort, size):
    sample = REPORT["independent"][cohort]
    sheets = sample["pairs"]
    assert len(sheets) == size
    assert sum(p["calls"] for p in sheets) == sample["calls"]
    assert sum(p["nanodollars"] for p in sheets) == sample["nanodollars"]
    assert sum(p["changed"] for p in sheets) == sample["changed"]
    for p in sheets:
        assert p["nanodollars"] <= 480_000_000
        assert p["machine_seconds"] >= p["check_seconds"] >= 0
        if p["degraded"]:
            assert not p["changed"]
        if not p["changed"]:
            assert p["old"] == p["new"]
        for arm in ("old", "new"):
            v = p[arm]
            assert "f1" not in v
            assert v["building_hits"] <= v["buildings"]
            assert v["nonstreet_hits"] <= v["nonstreet"]
            assert v["streets_passed"] <= v["streets"]
    for arm in ("old", "new"):
        for k, n in sample[arm].items():
            assert sum(p[arm][k] for p in sheets) == n
        uncovered = sum(sample[arm][k] for k in ("building_hits", "nonstreet_hits", "streets"))
        errors = uncovered - sample[arm]["streets_passed"]
        assert sum(sample[arm + "_origins"].values()) == errors
    assert sum(r["nanodollars"] for r in REPORT["independent"].values()) <= 4_800_000_000
