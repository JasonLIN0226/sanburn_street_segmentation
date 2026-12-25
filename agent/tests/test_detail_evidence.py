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


def test_grouped_replay_retains_plans_and_splits_source_transmission():
    spec = json.loads((EVAL / "trials/boston-a033.json").read_bytes())
    report = json.loads((EVAL / "reports/boston-a033.json").read_bytes())
    live = json.loads((EVAL / "reports/boston-a032-live.json").read_bytes())
    assert spec["previous"] == live["trial"]["workflow"]
    assert report["trial"] == {k: spec[k] for k in report["trial"]}
    assert report["replay_api_calls"] == 0
    assert [r["sheet"] for r in report["rows"]] == spec["sample"]
    for row, prior in zip(report["rows"], live["rows"], strict=True):
        assert row["sheet"] == prior["sheet"]
        assert row["unchanged_plan"] and row["native_different_px"] == 0
        assert row["original_actual_json_bytes"] == prior["transport"]["attempted_json_bytes"]
        assert row["images"][:5] == [5, 5, 4, 4, 0]
        assert all(1 <= n <= 4 for n in row["images"][5:])
        assert sum(row["images"][5:]) == prior["crops"]
        assert row["simulated_json_bytes"] > 0
        for (u, v), (w, h) in row["fitted"]:
            assert max(u, v) == 2304 and 2304 < max(w, h) <= 3072 and w * h <= 2304**2
            assert abs(w * v - h * u) <= max(w, h) / 2


def check_first_drafts(run):
    spec = json.loads((EVAL / f"trials/{run}.json").read_bytes())
    measured = json.loads((EVAL / f"reports/{run}-live.json").read_bytes())
    assert measured["trial"] == {k: spec[k] for k in measured["trial"]}
    rows = measured["rows"]
    assert [r["sheet"] for r in rows] == spec["sample"][: len(rows)]
    ss = measured["summary"]
    assert len(rows) == ss["attempts"] == ss["delivered"] and len(rows) > 0
    for field in (
        "usd",
        "seconds",
        "calls",
        "crops",
        "large_px",
        "detail_rounds",
        "extra_patch_px",
        "miss_patch_px",
    ):
        assert sum(r[field] for r in rows) == pytest.approx(ss[field])
    for field in ("iou", "bf15"):
        assert mean(r[field] for r in rows) == pytest.approx(ss[field])
    assert sum(r["transport"]["attempted_json_bytes"] for r in rows) == ss["attempted_json_bytes"]
    for r in rows:
        assert r["trace_and_manifest_verified"] and r["calls"] == r["matched_request_signatures"]
        assert 0 < r["usd"] <= spec["cap_usd_per_sheet"]
        assert r["detail_rounds"] <= spec["max_rounds"]
        assert r["crops"] <= r["detail_rounds"] * spec["max_crops_per_round"]
        assert r["large_px"] == r["extra_patch_px"] + r["miss_patch_px"]
        assert r["generation_images"] and len(r["generation_images"]) == r["calls"]
        assert r["bf10"] <= r["bf15"] <= r["bf20"] <= 1
        assert 0 <= r["iou"] <= 1
    return measured


def test_a032_paired_measurements():
    measured = check_first_drafts("boston-a032")
    assert measured["summary"]["attempts"] == 3
    assert all(row["transport"]["fallbacks"] > 0 for row in measured["rows"])


def test_a033_stopped_after_first_sheet_despite_passing_expansion_criteria():
    measured = check_first_drafts("boston-a033")
    assert measured["summary"]["attempts"] == 1
    first = measured["rows"][0]
    assert first["sheet"] == "13L" and measured["expansion"]["pass"]
    assert first["observations"] == measured["expansion"]["anchors"]
    assert first["observations"]["with_local_pair"] == first["observations"]["with_road_ids"] == 12
    assert first["generation_images"][:4] == [5, 4, 4, 0]
    assert first["generation_images"][-1] == 0 and first["validator_repairs"] == 1
    assert first["transport"]["continuations"] == first["calls"] - 1
    assert first["transport"]["fallbacks"] == 0


def test_a0331_cache_scenario_uses_fixed_usage_and_unmodified_prompts():
    prior = json.loads((EVAL / "trials/boston-a033.json").read_bytes())
    spec = json.loads((EVAL / "trials/boston-a0331.json").read_bytes())
    replay = json.loads((EVAL / "reports/boston-a0331.json").read_bytes())
    assert replay["trial"] == {k: spec[k] for k in replay["trial"]}
    for k in ("prompt_sha256", "small_sheet_prompt_sha256", "model", "effort", "sample"):
        assert spec[k] == prior[k]
    assert spec["previous"] == prior["workflow"] != spec["workflow"]
    assert replay["replay_api_calls"] == 0 and replay["sheet"] == "13L"
    last = 0
    for step in replay["rows"]:
        assert step["simulated_read"] == last
        last = step["input"] - 131
        assert last == step["simulated_read"] + step["simulated_write"]
        for prefix in ("", "simulated_"):
            hit, write = (step[prefix + name] for name in ("read", "write"))
            assert hit + write <= step["input"]
            usd = step["estimated_usd" if not prefix else "simulated_usd"]
            price = (step["input"] - hit - write) * 2 + hit / 10 + write * 2.5
            assert usd == pytest.approx((price + step["output"] * 10) / 1e6)
    for k, v in replay["summary"].items():
        assert sum(step[k] for step in replay["rows"]) == pytest.approx(v)
    actual = check_first_drafts("boston-a033")["summary"]
    assert actual["usd"] == replay["summary"]["estimated_usd"]
    assert actual["calls"] == len(replay["rows"])


def test_a0331_cost_gate_does_not_override_failed_quality_gate():
    measured = check_first_drafts("boston-a0331")
    first = measured["rows"][0]
    assert len(measured["rows"]) == 1 and first["sheet"] == "13L"
    usage, gate = first["usage"], measured["expansion"]
    assert gate["cached_fraction"] == pytest.approx(usage["cached_tokens"] / usage["input_tokens"])
    assert not gate["pass"] and not gate["checks"]["iou_held"]
    assert gate["checks"]["lower_estimated_cost"] and gate["checks"]["improved_cache_fraction"]
    assert first["observations"] == gate["anchors"]
    assert first["transport"]["continuations"] == first["calls"] - 1


def test_a034_replay_is_reversible_and_identifies_only_one_development_hold():
    spec = json.loads((EVAL / "trials/boston-a034.json").read_bytes())
    replay = json.loads((EVAL / "reports/boston-a034.json").read_bytes())
    prior = check_first_drafts("boston-a0331")
    assert replay["trial"] == {k: spec[k] for k in replay["trial"]}
    assert spec["previous"] == prior["trial"]["workflow"]
    assert spec["prompt_sha256"] != prior["trial"]["prompt_sha256"]
    assert replay["replay_api_calls"] == 0
    rows = replay["rows"]
    assert len(rows) == 14 and all(r["markers_round_trip"] for r in rows)
    assert sum(r["roads"] for r in rows) == 247
    assert sum(r["vertices"] for r in rows) == 3533
    assert sum(r["located_exits"] for r in rows) == 135
    assert all(r["issues_added"] == r["held"] for r in rows)
    (changed,) = [r for r in rows if not r["plan_unchanged"]]
    assert changed["held"] == 1 and changed["prior"] == "A03.3.1"
    assert changed["case"] == prior["rows"][0]["sheet"]
    for key in ("iou", "bf15", "large_px"):
        assert changed["before"][key] == prior["summary"][key]
    assert changed["before"]["large_px"] - changed["after"]["large_px"] == 23736


def test_a034_measured_13l_did_not_pass_expansion():
    measured = check_first_drafts("boston-a034")
    (row,) = measured["rows"]
    assert not measured["expansion"]["pass"]
    assert not measured["expansion"]["checks"]["sufficient_change"]
    assert row["projection_holds"] == row["validator_repairs"] == 0
    assert row["observations"]["with_local_pair"] == row["observations"]["with_road_ids"]


def test_a035_changes_only_geometry_after_a034_requests():
    spec = json.loads((EVAL / "trials/boston-a035.json").read_bytes())
    before = json.loads((EVAL / "trials/boston-a034.json").read_bytes())
    report = json.loads((EVAL / "reports/boston-a035.json").read_bytes())
    assert spec["previous"] == before["workflow"] != spec["workflow"]
    for k in ("model", "effort", "prompt_sha256", "small_sheet_prompt_sha256", "max_rounds"):
        assert before[k] == spec[k]
    assert report["trial"] == {k: spec[k] for k in report["trial"]}
    assert spec["live_sample"] == ["13R", "14R"]
    assert len(report["rows"]) == 15 and report["replay_api_calls"] == 0
    assert sum(row["provisional"] for row in report["rows"]) == 4
    assert sum(row["draft_holds"] for row in report["rows"]) == 1
    for row in report["rows"]:
        assert row["unchanged"] == (row["provisional"] + row["draft_holds"] == 0)
        if not row["unchanged"]:
            for stage in ("before", "after"):
                assert 0 <= row[stage]["iou"] <= 1 and 0 <= row[stage]["bf15"] <= 1
                assert row[stage]["large_px"] >= 0
    seed = report["rows"][-1]
    assert seed["case"] == "13L" and seed["prior"] == "A03.4"
    old = check_first_drafts("boston-a034")["summary"]
    assert all(old[k] == v for k, v in seed["before"].items())


def test_a035_preserves_failed_first_delivery_without_a_synthetic_score():
    report = json.loads((EVAL / "reports/boston-a035-stopped.json").read_bytes())
    spec = json.loads((EVAL / "trials/boston-a035.json").read_bytes())
    assert report["trial"] == {k: spec[k] for k in report["trial"]}
    assert report["development_check"]["pass"]
    seed = report["replayed_13L"]
    assert seed["matched_request_signatures"] == 6 and seed["new_calls"] == 0
    (row,) = report["live"]
    assert row["sheet"] == "13R" and row["delivery"] == "failed"
    assert row["iou"] is None and row["bf15"] is None
    assert row["calls"] == row["matched_request_signatures"] == 7
    assert 0 < row["estimated_usd"] <= spec["cap_usd_per_sheet"]


def test_a0351_mixed_sources_and_cost_are_reported_separately():
    trial = json.loads((EVAL / "trials/boston-a0351.json").read_bytes())
    recovery = json.loads((EVAL / "reports/boston-a0351.json").read_bytes())
    measured = json.loads((EVAL / "reports/boston-a0351-paired.json").read_bytes())
    for data in (recovery, measured):
        assert data["trial"] == {k: trial[k] for k in data["trial"]}
        assert data["expansion"]["pass"]
    assert recovery["replay_api_calls"] == 0
    rows = measured["rows"]
    assert [r["sheet"] for r in rows] == trial["sample"]
    assert [r["sheet"] for r in rows if r["incremental_calls"]] == trial["live_sample"] == ["14R"]
    assert [r["original_delivery"] for r in rows] == ["review", "failed", "review"]
    assert [r["zero_edges_removed"] for r in rows] == [0, 2, 3]
    for r, frozen in zip(rows[:2], recovery["rows"], strict=True):
        assert frozen["verified_labelme"] and frozen["preserved"]
        assert r["incremental_usd"] == r["incremental_calls"] == 0
        assert r["local_replay_s"] > 0
        assert all(r[k] == frozen[k] for k in ("sheet", "iou", "bf15", "large_px"))
    summary = measured["summary"]
    assert all(
        r["request_signatures_and_export_verified"]
        and r["matched_request_signatures"] == r["calls"]
        for r in rows
    )
    assert summary["incremental_usd"] == rows[-1]["usd"] == rows[-1]["incremental_usd"]
    assert summary["incremental_calls"] == rows[-1]["calls"] == 8
    for key in ("calls", "usd", "crops", "large_px", "extra_patch_px", "miss_patch_px"):
        assert summary[key] == pytest.approx(sum(r[key] for r in rows))
    for key in ("iou", "bf15"):
        assert summary[key] == pytest.approx(mean(r[key] for r in rows))


def check_pinned_replay(stub, previous):
    trial = json.loads((EVAL / "trials" / f"{stub}.json").read_bytes())
    report = json.loads((EVAL / "reports" / f"{stub}.json").read_bytes())
    prior = json.loads((EVAL / "trials" / f"{previous}.json").read_bytes())
    assert report["trial"] == {k: trial[k] for k in report["trial"]}
    assert trial["previous"] == prior["workflow"] != trial["workflow"]
    assert report["previous"] == prior["name"]
    assert not trial["live_sample"] and trial["cap_usd_per_sheet"] == 0
    assert report["incremental_usd"] == report["replay_api_calls"] == 0
    for key in ("model", "effort", "prompt_sha256", "small_sheet_prompt_sha256", "sample"):
        assert trial[key] == prior[key]
    rows = report["rows"]
    assert [row["sheet"] for row in rows] == trial["sample"]
    assert all(row["verified_labelme"] for row in rows)
    assert [row["request_signatures"] for row in rows] == [6, 7, 8]
    assert report["reconstructed_signatures"] == sum(r["request_signatures"] for r in rows)
    assert report["local_replay_s"] == pytest.approx(sum(r["local_replay_s"] for r in rows))
    paired = json.loads((EVAL / "reports/boston-a0351-paired.json").read_bytes())
    for row, record in zip(rows, paired["rows"], strict=True):
        assert row["original_delivery"] == record["original_delivery"]
        assert all(row["original_" + k] == record[k] for k in ("seconds", "usd", "crops"))
        assert row["same_png"] == (row["before"] == row["after"])
    for stage, name in (("before", prior["name"]), ("after", trial["name"])):
        score = report["comparison"][name]
        for r in rows:
            t = r[stage]
            assert t["large_px"] == t["extra_patch_px"] + t["miss_patch_px"]
        for key in score:
            aggregate = sum if key.endswith("_px") else mean
            assert score[key] == pytest.approx(aggregate(r[stage][key] for r in rows))
    return report


def test_a036_separates_gains_from_costly_underfill():
    result = check_pinned_replay("boston-a036", "boston-a0351")
    assert [x["same_png"] for x in result["rows"]] == [True, False, True]
    assert result["controls"]["unchanged"] == 17 and result["controls"]["plans"] == 18
    row = result["rows"][1]
    assert row["bank_alignments"] == 1 and row["held"] == 2
    before, banks, holds, both = result["ablation_13R"]
    assert all(
        row["before"][k] == before[k] and row["after"][k] == both[k]
        for k in ("iou", "bf15", "large_px")
    )
    assert before["miss_patch_px"] == banks["miss_patch_px"]
    assert holds["miss_patch_px"] == both["miss_patch_px"] > before["miss_patch_px"]
    assert before["large_px"] - banks["large_px"] == holds["large_px"] - both["large_px"]


def test_a0361_only_changes_the_paired_tips_and_preserves_previous_recoveries():
    result = check_pinned_replay("boston-a0361", "boston-a036")
    before = json.loads((EVAL / "reports/boston-a036.json").read_bytes())
    assert [r["same_png"] for r in result["rows"]] == [True, True, False]
    assert result["comparison"]["A03.6"] == before["comparison"]["A03.6"]
    assert result["controls"]["unchanged"] == 17
    assert result["controls"]["differences"][0]["case"] == "14R"
    for a, b in zip(result["rows"], before["rows"], strict=True):
        assert a["before"] == b["after"]
        assert a["observations"]["with_local_pair"] == a["observations"]["with_road_ids"] == 12
    final = result["rows"][-1]
    assert final["bank_alignments"] == 1 and not final["held"]
    assert final["before"]["large_px"] - final["after"]["large_px"] == 7250
    scan = result["registration"]["rows"]
    assert [row["sheet"] for row in scan] == [row["sheet"] for row in result["rows"]]
    assert sum(r["windows"] for r in scan) == 36
    assert sum(r["patches"] for r in scan) == 226
    assert sum(r["textured_windows"] for r in scan) == 35
    assert all(r["patches"] == r["exact_peak"] and r["max_offset_px"] == 0 for r in scan)
    assert sum(r["tip_patches"]["exact_peak"] for r in scan[1:]) == 5
    assert all(
        r["all_tips_in_note"] and r["other_note_pairs"] == r["other_pairs_near_ink"]
        for r in scan[1:]
    )
