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


@pytest.mark.parametrize(("trial", "previous"), [("a0371", "a037"), ("a0372", "a0371")])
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
