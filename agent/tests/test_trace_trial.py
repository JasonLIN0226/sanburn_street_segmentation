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
