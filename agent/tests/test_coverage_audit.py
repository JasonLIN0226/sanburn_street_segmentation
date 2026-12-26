import json
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_self_review import compare, disk


def test_self_review_registered_evidence():
    path = Path(__file__).resolve().parents[1] / "evaluation"
    report = json.loads((path / "reports/camden-a039.json").read_text())
    spec = json.loads((path / "trials/camden-a039.json").read_text())
    assert spec == report["trial"]
    assert (
        spec["previous"] == json.loads((path / "trials/boston-a0381.json").read_text())["workflow"]
    )
    assert spec["sample"] == spec["live_sample"] == ["NJ_CAMDEN_1885_06_0015"]
    usage = report["usage"]
    for key, cnt in usage["total"].items():
        assert cnt == pytest.approx(usage["before"][key] + usage["review"][key])
    assert sum(x["spent"] for x in usage["steps"]) / 1e9 == pytest.approx(usage["review"]["usd"])
    assert (
        usage["review"]["calls"] == len(usage["steps"])
        and usage["review"]["usd"] <= spec["cap_usd"]
    )
    assert report["coverage"] == 1 and report["tiles"] == 12
    a, b = report["before"], report["after"]
    for snapshot in (a, b):
        tp, fp, tn, fn = [snapshot[k] for k in ("tp", "fp", "tn", "fn")]
        assert snapshot["iou"] == pytest.approx(tp / (tp + fp + fn))
        assert snapshot["accuracy"] == pytest.approx((tp + tn) / (tp + fp + tn + fn))
        assert snapshot["recall"] == pytest.approx(tp / (tp + fn))
    changes = report["changes"]
    assert len(changes["by_box"]) == report["self_review"]["findings"]
    for name, t in changes["total"].items():
        assert t == sum(
            item[name]
            for item in [*changes["by_box"].values(), changes["outside"], changes["shared"]]
        )
    assert report["added_native"] == report["self_review"]["added_px"]
    assert changes["total"]["removed"] == 0
    assert a["fn"] - b["fn"] == b["tp"] - a["tp"] == changes["total"]["added_in_reference"]
    assert b["fp"] - a["fp"] == changes["total"]["added"] - changes["total"]["added_in_reference"]
    assert report["missing_recovered"] == pytest.approx((a["fn"] - b["fn"]) / a["fn"])
    assert report["large_misses_recovered"] == pytest.approx(
        report["recovered_in_large_misses"] / a["miss_patch_px"]
    )
    for name, t in (("before", a), ("after", b)):
        assert (
            sum(loc["area"] for loc in report["largest_missed_regions"][name]) == t["miss_patch_px"]
        )


def test_native_distance_is_preserved_on_coarse_grid():
    kernel = disk((200, 198), (66, 66), 15)
    assert kernel.shape == (11, 9)
    old = np.zeros((198, 200), bool)
    new = old.copy()
    new[15:120, 0:120] = 1
    ref = np.zeros((66, 66), bool)
    ref[5:40, :30] = 1
    out = compare(old, new, ref, [dict(id="a", box=[0, 15, 120, 120])])
    assert out["changes"]["by_box"]["a"]["added"] == 40 * 35
    assert out["before"]["iou"] == 0 and out["after"]["iou"] == 0.75
    assert out["large_misses_recovered"] == 1
    assert out["added_agreement"] == 0.75
    with pytest.raises(ValueError, match="only additions"):
        compare(new, old, ref, [])
    with pytest.raises(ValueError, match="Duplicate"):
        compare(old, new, ref, [dict(id="a", box=[0, 15, 120, 120])] * 2)


def test_empty_or_unchanged_is_not_a_perfect_recovery():
    mask = np.zeros((20, 20), bool)
    data = compare(mask, mask, mask, [])
    assert data["large_misses_recovered"] is None
    assert data["missing_recovered"] is None
    assert data["added_agreement"] is None
    assert data["after"]["iou"] is None


def test_posthoc_exit_probe_does_not_move_or_count_outside_the_image():
    from scripts.audit_self_review import exit_coverage

    mask = np.zeros((8, 101), bool)
    mask[-1, 0] = True
    candidate = mask.copy()
    candidate[-1] = True
    original = mask.copy()
    ends = [[0, 8], [101, 8]]
    road = dict(
        id="cross",
        polygon=[[0, 8], [101, 4], [0, 4]],
        exits=[dict(id="unknown"), dict(id="cut", side="south", endpoints=ends)],
    )
    inv = dict(roads=[road])
    assert exit_coverage(inv, mask, candidate) == [
        dict(
            road="cross",
            exit_id="cut",
            side="south",
            endpoints_in_ring=1,
            samples=101,
            before=1,
            after=101,
        )
    ]
    assert np.array_equal(mask, original)
    with pytest.raises(ValueError, match="same-sized"):
        exit_coverage(inv, mask, candidate[1:])
    for invalid in ([[0, 8], [102, 8]], [[0, -1], [101, 1]], [[3, 3], [3, 3]]):
        road["exits"][1]["endpoints"] = invalid
        with pytest.raises(ValueError, match="Invalid exit"):
            exit_coverage(inv, mask, candidate)


def test_camden_posthoc_audit_distinguishes_chords_from_review_grid():
    path = Path(__file__).resolve().parents[1] / "evaluation"
    report = json.loads((path / "reports/camden-a039.json").read_text())
    north = [row for row in report["exit_audit"] if row["side"] == "north"]
    assert len(north) == 5
    assert all(r["endpoints_in_ring"] == 1 for r in north)
    assert [sum(r[k] for r in north) for k in ("before", "after", "samples")] == [5, 503, 505]
    assert report["first_submit_audit"]["polygon_and_fixed_edges_unchanged"]
    assert report["first_submit_audit"]["trace"] == dict(checked=177, changed=0)
    assert all(r["recovered"] == 0 for r in report["largest_missed_regions"]["before"][:5])
    assert (
        report["largest_missed_regions"]["before"][:5] == report["largest_missed_regions"]["after"]
    )


def test_historical_edits_split_new_coverage_and_require_registered_grid():
    from scripts.audit_self_review import historical_edits

    pre = np.array([[255, 255], [0, 0]], np.uint8)
    ref = np.array([[0, 1], [0, 1]], np.uint8)
    initial = np.zeros_like(pre)
    candidate = np.ones_like(pre)
    result = historical_edits(pre, ref, initial, candidate)
    assert result["removed_at_review"] == dict(
        area=1, agreed_before=1, agreed_after=0, newly_covered=1
    )
    assert result["added_at_review"] == dict(
        area=1, agreed_before=0, agreed_after=1, newly_covered=1
    )
    assert sum(item["area"] for item in result.values()) == 4
    with pytest.raises(ValueError, match="same review grid"):
        historical_edits(pre[:1], ref, initial, candidate)


def test_disconnected_missed_regions_show_partial_recovery():
    ref = np.zeros((100, 200), bool)
    ref[10:80, 10:80] = True
    ref[10:60, 110:160] = True
    first = np.zeros_like(ref)
    second = first.copy()
    second[:, 100:] = ref[:, 100:]
    result = compare(first, second, ref, [], pre_edit=first)
    before = result["largest_missed_regions"]["before"]
    assert len(before) == 2 and before[0]["recovered"] == 0
    assert before[1]["area"] == before[1]["recovered"] > 0
    assert result["largest_missed_regions"]["after"] == before[:1]
    assert result["historical_edits"]["added_at_review"]["agreed_after"] == 2500


def test_camden_historical_edits_decompose_all_new_pixels():
    path = Path(__file__).resolve().parents[1] / "evaluation"
    report = json.loads((path / "reports/camden-a039.json").read_bytes())
    rows = report["historical_edits"]
    assert sum(x["newly_covered"] for x in rows.values()) == report["changes"]["total"]["added"]
    assert rows["removed_at_review"]["newly_covered"] == 335
    assert rows["added_at_review"]["newly_covered"] == 0
    for stage in ("before", "after"):
        assert (
            sum(x["agreed_" + stage] for x in rows.values())
            == report[stage]["tp"] + report[stage]["tn"]
        )
