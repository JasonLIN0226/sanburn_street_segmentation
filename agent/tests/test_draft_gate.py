"""A correct final mask cannot hide the quality of the submitted geometry."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.draft_gate import compare_runs, first_mask, measure
from streetops.masks import fingerprint
from streetops.sketch import TaggedSketch


def records():
    body = dict(
        roads=[
            dict(
                id="s",
                name="Along the river",
                polygon=[[0, 2], [7, 2, 1], [7, 9], [0, 9, 1]],
                radius=48,
                evidence="Banks",
                continuation="Visible extent",
                exits=[],
                obstacles=[],
            )
        ],
        exclusions=[dict(polygon=[[2, 3], [4, 3], [4, 5], [2, 5]], evidence="Island", radius=8)],
        unresolved=[],
        aliases=[],
        dismissed=[],
    )
    plan = TaggedSketch.model_validate(body).to_plan()
    calls = [dict(step="sheet.1.0", state="done", result=dict(name="submit_roads", arguments=body))]
    events = [
        dict(
            kind="tool_valid",
            data=dict(step="sheet.1.0", tool="submit_roads", input_sha256=fingerprint(body)),
        ),
        dict(kind="geometry_review", data=dict(draft_sha256=fingerprint(plan.model_dump()))),
    ]
    return calls, events


def test_literal_mask_precedes_snap_and_review():
    calls, events = records()
    expected = np.zeros((10, 9), np.uint8)
    expected[2:, 0:8] = 255
    expected[3:6, 2:5] = 0
    assert np.array_equal(first_mask(calls, events, "anchored_geometry", (9, 10)), expected)
    calls.insert(0, dict(calls[0], step="sheet.0.0"))
    with pytest.raises(ValueError, match="rejected"):
        first_mask(calls, events, "anchored_geometry", (9, 10))


@pytest.mark.parametrize("problem", ["bad_receipt", "bad_review", "unknown", "empty", "bad_size"])
def test_missing_and_inconsistent_submissions_fail_closed(problem):
    calls, events = records()
    memory = "anchored_geometry"
    size = (9, 10)
    if problem == "bad_receipt":
        calls[0]["result"]["arguments"]["roads"][0]["radius"] = 0
    elif problem == "bad_review":
        events[-1]["data"]["draft_sha256"] = "other"
    elif problem == "unknown":
        memory = "unspecified"
    elif problem == "empty":
        calls = []
    else:
        size = (4, 4)
    with pytest.raises(ValueError):
        first_mask(calls, events, memory, size)


def run(cost=20):
    report = dict(
        source="one",
        assignment="roads",
        reference_gt="v1",
        void="void",
        scope={"width": 100},
        fixed=[dict(box=[4, 4, 8, 8], rate=0), dict(box=[50, 55, 68, 72], rate=0.25)],
        hard=[dict(box=[80, 40, 85, 49], rate=0)],
        stats=dict(f1=0.99),
        roads=[
            dict(id=1, category="main", coverage=0.90),
            dict(id=2, category="main", coverage=0.75),
        ],
        events=dict(miss=[], extra=[]),
    )
    return dict(raw=report, final=deepcopy(report), cost_nusd=cost, degraded=False)


def test_quality_first_then_cost():
    assert compare_runs([(run(), run(19))])["pass_gate"]
    same = compare_runs([(run(), run())])
    assert same["quality_pass"] and not same["cheaper"] and not same["pass_gate"]
    updated = run(10)
    updated["raw"]["events"]["extra"] = [dict(major=True)]
    updated["final"]["stats"]["f1"] = 1
    result = compare_runs([(run(), updated)])
    assert not result["pass_gate"] and result["cheaper"]
    assert result["failures"] == [dict(source="one", stage="raw", reason="major_extra")]


def test_preserve_site_identity_and_main_ids():
    updated = run(5)
    raw = updated["raw"]
    raw["fixed"][1]["rate"] = 0
    raw["fixed"][0]["rate"] = 0.10
    raw["hard"][0]["rate"] = 0.10
    raw["roads"][0]["coverage"] = 0.89
    raw["roads"][1]["coverage"] = 0.99
    updated["final"]["stats"]["f1"] = 0.98
    updated["final"]["events"]["miss"] = [dict(major=True)]
    updated["degraded"] = True
    result = compare_runs([(run(), updated)])
    assert not result["quality_pass"]
    assert {f["reason"] for f in result["failures"]} == {
        "new_fixed_hit",
        "new_hard_hit",
        "major_miss",
        "lost_main_coverage",
        "degraded",
        "lower_macro_f1",
    }


def test_missing_or_different_reference_is_not_a_paired_score():
    for records in ([], [(run(), run()), (run(), run())], [(run(), run(0))]):
        with pytest.raises(ValueError):
            compare_runs(records)
    for key in ("source", "assignment", "reference_gt", "void", "scope", "fixed", "roads"):
        updated = run()
        updated["raw"][key] = [] if key in ("roads", "fixed") else "changed"
        with pytest.raises(ValueError):
            compare_runs([(run(), updated)])
    for v in (None, True, 1.1, float("nan")):
        updated = run()
        updated["raw"]["stats"]["f1"] = v
        with pytest.raises(ValueError):
            compare_runs([(run(), updated)])


def test_synthetic_native_intrusion_is_detected_even_after_perfect_repair():
    truth = np.zeros((480, 640), np.uint8)
    truth[220:270, :] = 1
    roads = [dict(id="s", name="Main street")]

    def grade(mask, box=(250, 130, 270, 150)):
        report, delta = measure(
            "synthetic", mask, truth, np.zeros_like(truth), truth, roads, fixed=[box], hard=[]
        )
        return report, delta

    perfect, _ = grade(truth)
    mask = truth.copy()
    mask[90:230, 160:360] = 1
    bad, delta = grade(mask)
    assert delta[135, 259] > 0 and bad["fixed"][0]["rate"] == 1.0
    assert perfect["stats"]["f1"] == 1 and bad["stats"]["f1"] < 1
    control = dict(raw=perfect, final=perfect, degraded=False, cost_nusd=100)
    candidate = dict(control, raw=bad, cost_nusd=50)
    result = compare_runs([(control, candidate)])
    assert {v["reason"] for v in result["failures"]} == {
        "major_extra",
        "new_fixed_hit",
        "lower_macro_f1",
    }
    with pytest.raises(ValueError, match="Probe"):
        grade(truth, (-1, 0, 15, 30))
