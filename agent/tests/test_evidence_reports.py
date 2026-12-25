"""Tests use the redacted development snapshot only. No private scans or database."""

import copy
import csv
import json
import runpy
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[1]
reports = root / "evaluation" / "reports"


def read(path):
    return json.loads(path.read_bytes())


def test_scorecard_rebuild_and_idempotency():
    build = runpy.run_path(str(root / "scripts" / "pilot_summary.py"))["build"]
    state = read(reports / "pilot-receipts.json")
    current = build(state)
    assert current == read(reports / "pilot.json")
    assert current["release"] == "blocked"
    assert current["frozen_development_sheets"] == 1
    assert not current["release_evidence"]["review_eligible"]
    assert current["pending_usd"] == 0
    assert current["estimated_usd"] <= current["budget_usd"] <= 50
    assert sum(row[7] for row in current["rows"] if row[1] == "在线") == pytest.approx(
        current["estimated_usd"]
    )
    assert all(v["legacy"]["delta_latency_fraction"] is None for v in current["pairs"].values())
    bad = copy.deepcopy(state)
    bad["jobs"].append(bad["jobs"][-1])
    with pytest.raises(ValueError, match="twice"):
        build(bad)
    bad = copy.deepcopy(state)
    bad["jobs"][0]["api_usd"] = 0
    with pytest.raises(ValueError):
        build(bad)
    bad = copy.deepcopy(state)
    bad["ledger_nano_usd"]["pending"] = 100
    with pytest.raises(ValueError):
        build(bad)


def test_all_metrics_have_an_evidence_class_but_missing_human_data_is_unscored():
    result = runpy.run_path(str(root / "scripts" / "evidence.py"))["make"]()
    assert result == read(reports / "evidence.json")
    rows = {r["id"]: r for r in result["rows"]}
    matrix = list(csv.DictReader((root / "evaluation" / "matrix.csv").read_text().splitlines()))
    assert len(rows) == len(matrix) and {x["id"] for x in matrix} == rows.keys()
    for key in ["H01", "H02", "H03", "H04", "H05", "C02", "C04", "T03", "Q09", "Q10"]:
        assert all(r is None for r in rows[key]["readings"])
    assert all(tuple(x.values()) and len(x) == 8 and all(x.values()) for x in matrix)
    assert all(len(r["readings"]) == len(result["versions"]) for r in rows.values())


def test_cost_recalculation_and_no_duplicate_diagnosis():
    info = runpy.run_path(str(root / "scripts" / "cost_breakdown.py"))["build"]()
    assert info == read(reports / "costs.json")
    assert len(info["arms"]) == read(reports / "pilot.json")["inference_runs"] + 1
    for v in info["arms"].values():
        assert sum(v["usd"].values()) == pytest.approx(v["total"])


def test_pilot_ui_is_a_frozen_redacted_view():
    build = runpy.run_path(str(root / "scripts/build_scorecard.py"))["scorecard"]
    card = build()
    assert card == read(root / "streetops/pilot-card.json")
    assert card["versions"] == ["A01", "A02", "A03"]
    assert len(card["metrics"]) == 45
    assert card["spend"] == read(reports / "pilot.json")["estimated_usd"]
    for arm in card["arms"][1:]:
        passed = all(arm[k] >= val for k, val in card["thresholds"].items())
        assert (
            passed
            == read(reports / "pilot.json")["pairs"]["ny2-" + arm["name"].lower()]["legacy"][
                "quality"
            ]
        )
    view = json.dumps(card)
    for item in read(reports / "pilot-receipts.json")["jobs"]:
        assert item["job"] not in view
        assert item["version_one"] not in view
    assert "data:image/" not in view and "reference_sha256" not in view


def test_area_and_boundary_diagnostics_reconcile_without_recounting_crops():
    spatial = read(reports / "spatial-audit.json")
    baseline = spatial["arms"][0]["scores"]
    for arm in spatial["arms"]:
        s = arm["scores"]
        b = arm["boundary"]
        change = arm["error_changes"]
        assert b["retained"] + b["gained"] == round(s["boundary_r_5"] * b["reference_px"])
        assert b["retained"] + b["lost"] == round(baseline["boundary_r_5"] * b["reference_px"])
        assert (
            sum(b[k] for k in ("retained", "missed_by_both", "gained", "lost")) == b["reference_px"]
        )
        assert change["fixed"] + change["common"] == baseline["fp"] + baseline["fn"]
        assert change["introduced"] + change["common"] == s["fp"] + s["fn"]
    for kind in ["edge", "area"]:
        regions = [x for x in spatial["regions"] if x["kind"] == kind]
        assert len(regions) == 3
        for i, r in enumerate(regions):
            assert r["errors"] == [p["fp"] + p["fn"] for p in r["scores"]]
            for other in regions[:i]:
                assert any(abs(r["box"][k] - other["box"][k]) >= 960 for k in (0, 1))


def test_real_recovery_evidence_is_for_the_pinned_first_draft():
    r = read(reports / "recovery.json")
    trial = read(reports / "ny2-a03.json")["trial"]
    assert r["trial"] == trial["id"] and r["workflow"] == trial["workflow"]
    assert r["revision_one_manifest"] == trial["manifest_sha256"]
    assert r["draft_mask_sha256"] == trial["scores"]["prediction_sha256"]
    assert r["source_sha256"] == trial["scores"]["scan_sha256"]
    assert r["saved_checkpoints"] == trial["requests"]
    assert r["steps_reused_on_restart"] == [v["step"] for v in trial["calls"]]
    assert r["new_generation_requests"] == r["new_count_requests"] == r["new_reservations"] == 0
    assert (
        r["process_attempts"] == 2 and r["recognized_lease_expiries"] == r["drafts_published"] == 1
    )
    assert r["approval"] is None
    assert set(r["byte_identical"]) == {
        "mask.png",
        "labelme.json",
        "review.json",
        "inventory.json",
        "ink-center.png",
    }


def test_review_sensitivity_is_separate_paired_and_linked_only_to_the_original_draft():
    from streetops.evaluation import DEFAULT_REVIEW_PX, REVIEW_RADII

    study = read(reports / "review-v2.json")
    card = read(root / "streetops/pilot-card.json")
    nav = card["navigation"]
    assert study["default_px"] == DEFAULT_REVIEW_PX == 15
    assert tuple(study["radii_px"]) == REVIEW_RADII
    assert not study["release_gate"] and card["release"] == "blocked"
    arms = read(reports / "spatial-audit.json")["arms"]
    assert nav["mask"] == arms[-1]["scores"]["prediction_sha256"]
    assert nav["scan"] == arms[-1]["scores"]["scan_sha256"]
    assert len(arms) == 5 and len(study["wide_regions"]) == len(study["regions"]) == 3
    assert len(card["arms"]) == 4
    for case, arm in zip(study["arms"], arms, strict=True):
        assert case["id"] == arm["id"]
        raw = arm["scores"]
        for key in ("prediction_sha256", "reference_sha256"):
            assert case[key] == raw[key]
        assert case["raw_fp_px"] == raw["fp"] and case["raw_fn_px"] == raw["fn"]
        prev_total = raw["fp"] + raw["fn"]
        prev_f = 0
        for t in REVIEW_RADII:
            v = case["results"][str(t)]
            assert v["radius_px"] == t
            assert v["patch_count"] == v["patch_fp_count"] + v["patch_fn_count"]
            assert v["patch_px"] == v["patch_fp_px"] + v["patch_fn_px"]
            assert v["outside_px"] == v["outside_fp_px"] + v["outside_fn_px"] <= prev_total
            assert v["boundary_f1"] >= prev_f
            if t in (5, 10):
                assert v["boundary_f1"] == raw[f"boundary_f1_{t}"]
            prev_total = v["outside_px"]
            prev_f = v["boundary_f1"]
    main = study["arms"][-1]["results"]["15"]
    assert main["patch_count"] == 4 and main["patch_fp_count"] == 1
    assert main["outside_px"] == 28178
    assert sum(w["pixels"]["15"] for w in nav["windows"]) == main["patch_px"] == 8609
    for group in ("wide_regions", "regions"):
        for i, region in enumerate(study[group]):
            x, y, x1, y1 = region["box"]
            assert x1 - x == y1 - y == 960
            if group == "wide_regions":
                assert nav["windows"][i]["box"] == region["box"]
            for prior in study[group][:i]:
                assert abs(prior["box"][0] - x) >= 960 or abs(prior["box"][1] - y) >= 960
    assert card["arms"][-1]["review"] == study["arms"][-1]["results"]


def test_native_patch_plane_packed_for_display_preserves_sign_and_area():
    import base64
    import io

    import numpy as np
    from PIL import Image

    module = runpy.run_path(str(root / "scripts/build_eval_report.py"))
    tile = np.zeros((90, 150), np.uint8)
    for j in range(4):
        tile[10:30, 25 * j : 25 * j + 20] = 1 << (2 * j)
        tile[50:70, 25 * j : 25 * j + 20] = 2 << (2 * j)
    for size in [(144, 80), (40, 20)]:
        encoded = module["patch_png"](tile, (2, 3, 146, 83), size)
        img = Image.open(io.BytesIO(base64.b64decode(encoded.split(",")[1])))
        assert img.size == size
        if size == (144, 80):
            assert np.array_equal(np.asarray(img), tile[3:83, 2:146])
        else:
            assert set(np.unique(img)) == set(np.unique(tile))


def test_continuation_evidence_reconciles_without_rewriting_pilot():
    import hashlib

    from scripts.pilot_summary import price_check, verdict

    original = read(reports / "ny2-a03.json")["trial"]
    data = read(reports / "ny2-a03-ws.json")
    t = data["trial"]
    spec = root / "evaluation/trials/ny2-a03-ws.json"
    assert hashlib.sha256(spec.read_bytes()).hexdigest() == data["spec_sha256"]
    assert read(spec)["transport"] == "websocket"
    assert (
        read(spec)["source_sha256"]
        == t["scores"]["scan_sha256"]
        == original["scores"]["scan_sha256"]
    )
    assert (
        read(spec)["reference_sha256"]
        == t["scores"]["reference_sha256"]
        == original["scores"]["reference_sha256"]
    )
    assert t["pending_usd"] == 0 and t["api_usd"] <= read(spec)["cap_usd"]
    assert t["api_usd"] == sum(price_check(call) for call in t["calls"]) / 1e9
    assert t["state_at_scoring"] == "review" and t["revision_scored"] == 1
    assert t["requests"] == len(t["calls"]) == 2 and t["attempts"] == 1
    assert t["alerts"] == sum(t["alert_counts"].values())
    assert data["release"] == "blocked" and data["decision"]["pixel_non_regression"]
    rules = read(root / "evaluation/profiles/pilot.json")["comparison"]
    assert data["matched_a03"] == verdict(original, t, rules)
    assert data["matched_a03"]["status"] == "incomplete"
    card = read(root / "streetops/pilot-card.json")
    assert card["followup"]["review"] == t["review"]
    assert t["review"]["5"]["boundary_f1"] == t["scores"]["boundary_f1_5"]
    assert t["review"]["15"]["patch_count"] == 4
    assert t["job"] not in json.dumps(card)
    ledger = data["ledger_at_trial"]
    assert ledger["estimated_usd"] == pytest.approx(card["spend"] + card["followup"]["usd"])
    assert ledger["remaining_usd"] + ledger["estimated_usd"] == pytest.approx(ledger["budget_usd"])
    assert ledger["budget_usd"] <= 50 and not ledger["pending_usd"]
    assert [v["images"] for v in t["transfers"]] == [13, 13, 2]
    assert [v["continuation"] for v in t["transfers"]] == [False, False, True]
    stats = t["metrics"]["transport"]
    assert sum(v["json_bytes"] for v in t["transfers"]) == stats["attempted_json_bytes"]
    assert stats["count_requests"] == stats["continuations"] == 1 and stats["fallbacks"] == 0
    assert t["calls"][1]["usage"]["input_tokens"] < t["continuation_budget"][0]["input_allowance"]
    recovery = read(reports / "a03-ws-recovery.json")
    assert recovery["draft_mask_sha256"] == t["scores"]["prediction_sha256"]
    assert recovery["workflow"] == t["workflow"]
    assert recovery["saved_checkpoints"] == 2 and len(recovery["byte_identical"]) == 5
    assert recovery["new_generation_requests"] == recovery["new_count_requests"] == 0


def test_same_proposal_payload_comparison_is_separate_from_live_trial():
    result = read(reports / "a03-transport.json")
    a03 = read(reports / "ny2-a03.json")["trial"]
    assert result["prediction_sha256"] == a03["scores"]["prediction_sha256"]
    assert result["paid_requests"] == 0
    http, ws = result["http"], result["websocket"]
    for mode, expected in [(http, [13, 13, 17, 17]), (ws, [13, 13, 4])]:
        assert [r["images"] for r in mode["requests"]] == expected
        assert mode["image_occurrences"] == sum(expected)
        assert mode["total_json_bytes"] == sum(r["json_bytes"] for r in mode["requests"])
        assert mode["logical_input_signatures_match"] and mode["mask_png_identical"]
    assert result["total_fraction_saved"] == 1 - ws["total_json_bytes"] / http["total_json_bytes"]
    assert (
        result["second_generation_fraction_saved"]
        == 1 - ws["requests"][-1]["json_bytes"] / http["requests"][-1]["json_bytes"]
    )
