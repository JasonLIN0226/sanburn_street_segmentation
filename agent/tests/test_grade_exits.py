"""Counterexamples for the offline exit sensitivity check."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

from scripts.grade_exits import evaluate, flagged_ends, support
from scripts.grade_reference import V1_SHA256
from streetops.masks import digest
from streetops.store import A071_SURVEY_WORKFLOW


def road():
    return dict(
        id="through",
        polygon=[[45, 0], [55, 0], [55, 22], [55, 90], [45, 90], [45, 22]],
        fixed_edges=[5, 0, 1],
        exits=[dict(evidence="From (55,22) and [45,22] to [45,0] and (55,0)")],
    )


def scene():
    gt = np.zeros((100, 100), bool)
    gt[:91, 45:56] = True
    return gt


def test_paired_report_separates_spend_from_estimates_and_recomputes_all_scopes():
    root = Path(__file__).resolve().parents[1]
    folder = root / "evaluation"
    data = json.loads((folder / "reports/sol-a08.json").read_bytes())
    versions = {r["name"]: r for r in json.loads((folder / "versions.json").read_bytes())}
    assert data["reference_sha256"] == V1_SHA256
    assert data["grader_sha256"] == digest(root / "scripts/grade_exits.py")
    assert data["workflow"] == versions["A08"]["source_only"]["workflow"]
    assert data["baseline_workflow"] == versions["A07.1"]["source_only"]["workflow"]
    assert data["baseline_workflow"] == A071_SURVEY_WORKFLOW
    pairs = data["pairs"]
    assert len(pairs) == 3 and len({p["case"] for p in pairs}) == 3
    for pair in pairs:
        assert pair["shared_survey"] and pair["matched_request_views"] == 16
        assert not pair["same_header"]
        before, after = pair["before"], pair["after"]
        assert [c["step"] for c in before["calls"]] == ["survey.0", "sheet.0.0"]
        assert [c["step"] for c in after["calls"]] == ["sheet.0.0"]
        assert after["fresh_usd"] == pytest.approx(
            before["calls"][0]["usd"] + after["measured_usd"]
        )
        assert after["fresh_s"] == pytest.approx(before["survey_stage_s"] + after["other_stages_s"])
        for a in [before, after]:
            assert a["complete"] and not (a["repairs"] or a["cached"])
            assert a["measured_usd"] == pytest.approx(
                sum(2 * c["tokens_in"] + 10 * c["tokens_out"] for c in a["calls"]) / 1e6
            )
            scope = a["quality"]
            assert scope["supported"]["extra"] == scope["full"]["extra"]
            assert (
                scope["supported"]["reviewed"]
                == scope["full"]["reviewed"] - pair["scope"]["ignored"]
            )
            for q in scope.values():
                recall = 1 - q["missed"] / q["reviewed"]
                precision = 1 - q["extra"] / q["predicted"]
                assert q["tolerant_f1"] == pytest.approx(
                    2 * recall * precision / (recall + precision)
                )
                assert q["iou"] == pytest.approx(
                    (q["reviewed"] - q["raw_missed"]) / (q["reviewed"] + q["raw_extra"])
                )
    for side, summary in data["aggregate"].items():
        arms = [p[side] for p in pairs]
        assert sum(a["covered_90"] for a in arms) == summary["passed"]
        for region, quality in summary["quality"].items():
            for key, value in quality.items():
                assert value == pytest.approx(mean(a["quality"][region][key] for a in arms))
        assert summary["spending"]["equivalent_usd"] == pytest.approx(
            sum(a["fresh_usd"] for a in arms)
        )
    assert data["incremental_usd"] == pytest.approx(sum(p["after"]["measured_usd"] for p in pairs))


def test_only_documented_extension_is_omitted_and_prediction_cannot_move_it():
    gt = scene()
    roads = [road()]
    void, owner, info = support(gt, roads)
    assert info["applied"] == 1 and int(void.sum()) == 23 * 11
    p = gt & ~void
    p[0:2, 62] = True
    p[24:26, 45:56] = False
    results, delta = evaluate(p, gt, void, owner, roads, tolerance=0)
    assert results["full"]["missed"] == 25 * 11
    assert results["supported"]["missed"] == 22
    assert results["supported"]["extra"] == results["full"]["extra"] == 2
    assert delta[0, 62] == 1 and delta[24, 52] == -1 and not delta[void].any()
    assert results["roads"][0]["missed"] == 22
    empty, _ = evaluate(p & False, gt, void, owner, roads)
    assert empty["supported"]["tolerant_f1"] == 0
    assert empty["roads"][0]["coverage"] == 0


def test_crossings_survive_even_in_the_outer_margin():
    gt = scene()
    gt[4:9, :] = True
    cross = dict(id="cross", polygon=[[0, 4], [100, 4], [100, 8], [0, 8]], exits=[], fixed_edges=[])
    roads = [road(), cross]
    void, owner, _ = support(gt, roads)
    assert not void[4:9].any() and not owner[4:9, 45:56].any()
    pred = gt.copy()
    pred[:10] = False
    q, _ = evaluate(pred, gt, void, owner, roads, tolerance=0)
    assert q["supported"]["missed"] == 500 and q["roads"][1]["coverage"] == 0
    assert q["roads"][0]["coverage"] == 1


def test_two_point_short_cap_is_highlighted_but_its_errors_still_count():
    gt = scene()
    r = road()
    r["exits"][0]["evidence"] = "Cap from (45,0) to (55,0)"
    # Long unsupported run exceeds a street width and remains unflagged.
    v, o, _ = support(gt, [r])
    assert not flagged_ends([r], o)[0].any()
    r["polygon"][2][1] = r["polygon"][-1][1] = 6
    v, o, _ = support(gt, [r])
    flags, count = flagged_ends([r], o)
    assert count == 1 and flags.sum() == 7 * 11 and not v.any()
    report, delta = evaluate(gt & ~flags, gt, v, o, [r], tolerance=0)
    assert report["supported"]["missed"] == 77 and (delta[flags] == -1).all()
    r["exits"][0]["evidence"] += " after (45,6) and (55,6)"
    v, o, _ = support(gt, [r])
    assert np.array_equal(v, flags) and not flagged_ends([r], o)[0].any()


@pytest.mark.parametrize("case", ["three", "uncertain", "interior", "no_record", "nonconvex"])
def test_incomplete_exits_and_internal_features_stay_scored(case):
    item = road()
    if case == "three":
        item["exits"][0]["evidence"] = "(45,0) (55,0) (55,22)"
    elif case == "uncertain":
        item["fixed_edges"] = [5, 0]
    elif case == "interior":
        item["polygon"][:2] = [[45, 17], [55, 17]]
        item["exits"][0]["evidence"] = "(45,17) (55,17) (55,22) (45,22)"
    elif case == "nonconvex":
        item["polygon"][0] = [56, 0]
        item["exits"][0]["evidence"] = "(56,0) (55,0) (55,22) (45,22)"
    else:
        item["exits"] = []
    assert not support(scene(), [item])[0].any()


def test_tolerance_uses_original_neighbors_and_street_only_exclusions():
    gt = scene()
    v, o, _ = support(gt, [road()])
    pred = gt.copy()
    pred[2, 44] = True
    q, _ = evaluate(pred, gt, v, o, [road()], tolerance=1)
    assert q["supported"]["extra"] == 0
    assert q["supported"]["raw_extra"] == 1
    v[3, 44] = True
    with pytest.raises(ValueError, match="street-only"):
        evaluate(pred, gt, v, o, [road()])


def test_empty_reference_and_inclusive_sheet_coordinates():
    gt = np.zeros((100, 100), bool)
    pred = scene()
    v, o, _ = support(gt, [])
    q, _ = evaluate(pred, gt, v, o, [])
    assert q["supported"]["empty_false_alarm"] and q["full"]["tolerant_f1"] is None
    a = road()
    a["polygon"] = [[100 - x, 100 - y] for x, y in a["polygon"]]
    a["exits"][0]["evidence"] = "(45,100) (55,100) (45,78) (55,78)"
    v, _, _ = support(np.ones_like(gt), [a])
    assert v[78:, 45:56].all() and not v[:78].any()
    a["polygon"][0][1] += 1
    with pytest.raises(ValueError, match="Invalid reference polygon"):
        support(gt, [a])
