"""Aggregate the public development counts without shipping any private imagery."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "evaluation"


def test_printed_banks_pilot_keeps_the_regression_and_excludes_unrun_sheets():
    spec = json.loads((ROOT / "trials/boston-a037.json").read_bytes())
    report = json.loads((ROOT / "reports/boston-a037.json").read_bytes())
    assert report["trial"] == spec
    assert report["completed"] == ["13R"]
    assert set(report["not_run"]) == {"13L", "14R"}
    sheets = report["sheets"]
    assert list(sheets) == spec["sample"]
    for version, expected_calls, expected_crops in (
        ("Archive", 34, 55),
        ("A03.6.1", 23, 33),
        ("A03.7", 9, 20),
    ):
        rows = [sheet[version] for sheet in sheets.values() if version in sheet]
        assert sum(r["calls"] for r in rows) == expected_calls
        assert sum(r["crops"] for r in rows) == expected_crops
        for r in rows:
            tools = r["tools"]
            assert tools["observation_batches"] == [4] * 3
            assert r["calls"] == (
                tools["overview_requests"]
                + tools["empty_controls"]
                + len(tools["observation_batches"])
                + len(tools["details"])
                + tools["submission_attempts"]
            )
            assert sum(tools["details"]) == tools["verified_detail_inputs"] == r["crops"]
            assert r["near_ink"] == [101] * 4
            assert r["extra_patch_px"] + r["miss_patch_px"] == r["large_px"]
    prior, pilot = [sheets["13R"][k] for k in ("A03.6.1", "A03.7")]
    assert prior["probes_correct"] == [0] * 4 and pilot["probes_correct"] == [101] * 4
    assert pilot["iou"] < prior["iou"] and pilot["large_px"] > prior["large_px"]
    assert pilot["usd"] == pytest.approx(report["live_audit"]["spend_usd"])


@pytest.mark.parametrize(
    ("trial", "previous"),
    [("a0371", "a037"), ("a0372", "a0371"), ("a0373", "a0372"), ("a038", "a0373")],
)
def test_fresh_three_sheet_probes_are_separate_from_reference_agreement(trial, previous):
    from statistics import mean

    spec = json.loads((ROOT / f"trials/boston-{trial}.json").read_bytes())
    report = json.loads((ROOT / f"reports/boston-{trial}.json").read_bytes())
    parent = json.loads((ROOT / f"trials/boston-{previous}.json").read_bytes())
    assert report["trial"] == spec and spec["previous"] == parent["workflow"]
    assert spec["line_audit"] == parent["line_audit"]
    assert list(report["sheets"]) == spec["sample"]
    for label, summary in report["summary"].items():
        rows = [report["sheets"][k][label] for k in spec["sample"]]
        assert sum(sum(row["probes_correct"]) for row in rows) == summary["probes_correct"]
        assert summary["iou"] == pytest.approx(
            mean(row["tp"] / (row["tp"] + row["fp"] + row["fn"]) for row in rows)
        )
        for key in ("usd", "calls", "crops", "seconds"):
            assert summary[key] == pytest.approx(sum(row[key] for row in rows))
        for row in rows:
            q = row["proximity"]
            assert q["fraction"] == pytest.approx(q["within15"] / q["boundary_samples"])
            if label == spec["name"]:
                audit = row["audit"]
                assert audit["attempts"] == 1 and audit["checkpoint_reuses"] == 0
                assert audit["verified_export"] and audit["new_paid_calls"] == row["calls"]
                assert sum(audit["details"]) == row["crops"]
    if trial == "a0371":
        assert report["summary"][spec["name"]]["calls"] == 27
        assert report["sheets"]["14R"][spec["name"]]["probes_correct"] == [101, 101, 0, 0]
    else:
        earlier = json.loads((ROOT / "reports/boston-a0371.json").read_bytes())
        for k, item in report["sheets"].items():
            for baseline in ("Archive", "A03.6.1"):
                assert item[baseline] == earlier["sheets"][k][baseline]
            current = item[spec["name"]]
            assert current["usd"] <= spec["cap_usd_per_sheet"]
            audit = current["audit"]
            assert len(audit["details"]) <= spec["max_rounds"]
            assert max(audit["details"]) <= spec["max_crops_per_round"]
            assert len(audit["print_checks"]) == 1
            assert len(audit["bank_passes"]) == 1
            assert audit["print_checks"][0]["paired_strokes"] <= audit["events"]["bank_retraces"]


def test_printed_stroke_and_termination_checks_cover_different_failure_modes():
    from collections import Counter

    data = json.loads((ROOT / "reports/boston-a0373.json").read_bytes())
    spec = data["trial"]
    assert spec["tip_audit"]["counts"] == [6, 6, 4]
    assert spec["tip_audit"]["along_native_px"] == 15
    assert spec["tip_audit"]["inward_native_px"] == [4, 6, 8]
    assert spec["order"][0] == "13R"
    for version, totals in data["free_tip_summary"].items():
        items = Counter()
        for key, n in zip(spec["sample"], spec["tip_audit"]["counts"], strict=True):
            tips = data["ends"][key][version]
            assert len(tips) == n
            items.update(tips)
        assert items == Counter(totals)
        assert set(items) <= {"stop", "overrun", "miss", "reversed"}
        assert sum(items.values()) == 16
    assert data["free_tip_summary"]["A03.7.2"]["stop"] == 11
    previous = json.loads((ROOT / "reports/boston-a0372.json").read_bytes())
    assert previous["summary"]["A03.7.2"]["probes_correct"] == 1212
    for key in spec["sample"]:
        row = data["sheets"][key][spec["name"]]
        stages = row["audit"]["pre_render"]
        assert stages["fresh_render"]["iou"] == row["iou"]
        assert stages["fresh_render"]["f1"] == row["bf15"]
        assert stages["fresh_render"]["examined"] == sum(row["probes_correct"])
    assert min(data["sheets"]["13R"][spec["name"]]["probes_correct"]) >= 95
    assert data["ends"]["13R"][spec["name"]][:4].count("stop") >= 3


def test_inset_samples_reproduce_the_frozen_votes_even_when_the_ink_is_thick():
    data = json.loads((ROOT / "reports/boston-a0373.json").read_bytes())
    outcomes = {
        (True, False): "stop",
        (True, True): "overrun",
        (False, False): "miss",
        (False, True): "reversed",
    }
    for sheet, rows in data["tip_insets"]["sheets"].items():
        assert set(rows) == {"dark", *data["free_tip_summary"]}
        for version in data["free_tip_summary"]:
            values = rows[version]
            assert len(values) == len(rows["dark"])
            for raw, expected in zip(values, data["ends"][sheet][version], strict=True):
                pair = raw.split("/")
                assert len(pair) == 2 and all(len(s) == 3 and set(s) <= {"0", "1"} for s in pair)
                assert outcomes[tuple(s.count("1") >= 2 for s in pair)] == expected
    tips = data["tip_insets"]["sheets"]["14R"]
    assert tips["dark"][2] == "111/000"
    assert tips["A03.7.3"][2] == "000/000"
    assert data["ends"]["14R"]["A03.7.3"][2] == "miss"


def test_disjoint_review_areas_only_explain_part_of_the_change():
    data = json.loads((ROOT / "reports/boston-a0373.json").read_bytes())
    regions = data["posthoc_regions"]["large_px"]
    total = data["summary"]
    for version, rows in regions.items():
        assert set(rows) == {"13L Bowker", "13L Chardon", "14R Charlestown", "14R Depot"}
        assert all(isinstance(n, int) and n >= 0 for n in rows.values())
        for sheet in ("13L", "14R"):
            local = sum(n for area, n in rows.items() if area.startswith(sheet))
            assert local <= data["sheets"][sheet][version]["large_px"]
        assert sum(rows.values()) <= total[version]["large_px"]
    before, after = "A03.6.1", "A03.7.3"
    change = total[after]["large_px"] - total[before]["large_px"]
    regional_change = sum(regions[after].values()) - sum(regions[before].values())
    assert round(100 * regional_change / change, 1) == 70.3
