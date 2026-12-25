"""Aggregate published offline comparisons without access to private sheets."""

import json
from pathlib import Path
from statistics import mean

import pytest

EVAL = Path(__file__).resolve().parents[1] / "evaluation"


def test_detail_offline_report_matches_independent_protocol():
    spec = json.loads((EVAL / "trials/boston-a032.json").read_bytes())
    report = json.loads((EVAL / "reports/boston-a032.json").read_bytes())
    assert report["trial"] == {k: spec[k] for k in report["trial"]}
    assert report["replay_api_calls"] == 0 and report["type"].startswith("offline")
    rows = report["rows"]
    assert [v["sheet"] for v in rows] == spec["sample"]
    assert all(v["a031_plan_a032_vs_archived_a031_native_different_px"] == 0 for v in rows)
    assert sum(v["a031_crop_count"] for v in rows) == 12
    assert sum(v["old_crop_count"] for v in rows) == 55
    areas = [v["a031_large_area"] for v in rows]
    assert sum(areas) == 105386
    assert sum(v["a031_large_already_disagreed_before_snap"] for v in rows) == 104902
    for v in rows:
        seen = v["a031_large_seen_by_first_n_archive_crops"]
        assert list(seen) == ["4", "8", "12", "16", "20"]
        assert list(seen.values()) == sorted(seen.values())
        assert 0 <= seen["4"] <= seen["20"] <= v["a031_large_area"]
    before = mean(r["old_plan_attempt_iou"][-1] - r["a031_plan_iou"] for r in rows)
    after = mean(r["old_final_iou"] - r["a031_final_iou"] for r in rows)
    assert before == pytest.approx(0.06141, abs=0.00001)
    assert after == pytest.approx(0.06040, abs=0.00001)


def test_bounded_archive_crop_replay_is_a_capacity_check_only():
    report = json.loads((EVAL / "reports/detail-capacity.json").read_bytes())
    original = json.loads((EVAL / "reports/boston-a032.json").read_bytes())
    assert report["live_requests"] == 0
    assert report["round_crop_totals"] == [4, 8, 12, 16]
    covered = [0] * 4
    area = 0
    for row, raw in zip(report["rows"], original["rows"], strict=True):
        assert row["sheet"] == raw["sheet"]
        assert row["large_area"] == raw["a031_large_area"]
        area += row["large_area"]
        assert row["count_images"] == 13
        assert row["generation_images"] == [13, 4, 4, 4, 4]
        first, *delta = row["generation_bytes"]
        assert len(delta) == 4 and all(0 < amount < first for amount in delta)
        assert sorted(row["covered_by_prefix"]) == row["covered_by_prefix"]
        for i, n in enumerate(report["round_crop_totals"]):
            measured = row["covered_by_prefix"][i]
            assert 0 <= measured <= raw["a031_large_seen_by_first_n_archive_crops"][str(n)]
            covered[i] += measured
    assert [round(100 * x / area, 1) for x in covered] == [33.8, 38.8, 55.8, 63.0]
