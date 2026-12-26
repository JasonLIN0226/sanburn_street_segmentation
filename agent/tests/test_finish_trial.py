"""The local finish is a paired evaluation, never a second batch of inference."""

import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "evaluation"


def test_finish_reuses_native_parent_and_frozen_audits():
    report = json.loads((ROOT / "reports/boston-a0381.json").read_bytes())
    parent = json.loads((ROOT / "reports/boston-a038.json").read_bytes())
    spec = report["trial"]
    assert spec == json.loads((ROOT / "trials/boston-a0381.json").read_bytes())
    assert spec["sample"] == parent["trial"]["sample"] == ["13L", "13R", "14R"]
    assert spec["parents"] == dict.fromkeys(spec["sample"], parent["trial"]["id"])
    assert spec["previous"] == parent["trial"]["workflow"]
    assert spec["mode"] == "local_geometry" and not spec["live_sample"]
    assert report["parent_summary"] == parent["summary"]
    summary = report["summary"]
    assert summary["added_model_usd"] == summary["new_model_calls"] == spec["new_model_calls"] == 0
    for name in ("tip_audit", "line_audit", "link_audit", "prompt_sha256"):
        assert spec[name] == parent["trial"][name]
    votes, controls, tips, rows = [], [], [], []
    for i, key in enumerate(spec["sample"]):
        row = report["sheets"][key]
        rows.append(row)
        assert row["original_unchanged"] and row["reproduced_parent"] and row["verified_labelme"]
        assert 0 < row["geometry_s"] <= row["local_total_s"]
        assert row["iou"] == pytest.approx(row["tp"] / (row["tp"] + row["fp"] + row["fn"]))
        assert row["large_px"] == row["miss_patch_px"] + row["extra_patch_px"]
        assert len(row["probes_correct"]) == spec["line_audit"]["strokes_per_sheet"]
        assert all(
            0 <= s <= spec["line_audit"]["samples_per_stroke"] for s in row["probes_correct"]
        )
        assert row["kinds"] == parent["connections"][key]["A03.8"]["kind"]
        assert len(row["links"]) == spec["link_audit"]["counts"][i]
        assert row["sensitivity_4_8_12_16"][1] == sum(row["links"])
        assert len(row["controls"]) == spec["link_audit"]["controls"][i]
        assert row["controls"] == [x <= 0.1 for x in row["control_coverage"]]
        assert len(row["tip_stops"]) == spec["tip_audit"]["counts"][i]
        votes.extend(zip(row["kinds"], row["links"], strict=True))
        controls.extend(row["controls"])
        tips.append(row["tip_stops"])
    for kind in ("junction", "frame", "width"):
        subset = [flag for k, flag in votes if k == kind]
        assert summary[kind] == [sum(subset), len(subset)]
    assert summary["connected"] == sum(flag for _, flag in votes)
    assert summary["clear"] == sum(controls)
    assert summary["probes_correct"] == sum(sum(r["probes_correct"]) for r in rows)
    assert summary["all_stops"] == sum(map(sum, tips))
    assert summary["free_stops"] == sum(tips[0][:2] + tips[1] + tips[2][2:])
    for field in ("iou", "bf10", "bf15", "bf20", "precision", "recall"):
        assert summary[field] == pytest.approx(mean(r[field] for r in rows))
    for field in ("large_px", "miss_patch_px", "extra_patch_px", "geometry_s", "local_total_s"):
        assert summary[field] == pytest.approx(sum(r[field] for r in rows))
    for field in ("banks", "outlets", "held"):
        assert summary[field] == sum(r["work"][field] for r in rows)


def test_changes_reconstruct_parent_overlap_without_counting_regions_twice():
    report = json.loads((ROOT / "reports/boston-a0381.json").read_bytes())
    parent = json.loads((ROOT / "reports/boston-a038.json").read_bytes())
    for key, audit in report["change_audit"]["sheets"].items():
        row = report["sheets"][key]
        summary = audit["total"]
        areas = [*audit["by_box"].values(), audit["outside"], audit["shared"]]
        assert len(audit["by_box"]) == sum(row["work"].values())
        for name, value in summary.items():
            assert value == sum(region[name] for region in areas)
        for region in audit["by_box"].values():
            assert 0 <= region["added_in_reference"] <= region["added"]
            assert 0 <= region["added_in_archive"] <= region["added"]
            assert 0 <= region["removed_in_reference"] <= region["removed"]
        diff = summary["added_in_reference"] - summary["removed_in_reference"]
        tp = row["tp"] - diff
        fp = row["fp"] - summary["added"] + summary["removed"] + diff
        fn = row["fn"] + diff
        assert tp / (tp + fp + fn) == pytest.approx(parent["sheets"][key]["A03.8"]["iou"])
