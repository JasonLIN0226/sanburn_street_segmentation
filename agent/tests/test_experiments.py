import json
from pathlib import Path

import pytest

from streetops.experiments import (
    cluster_delta,
    release_evidence,
    repeatability,
    trial_decision,
    validate_split,
)
from streetops.metrics import cohort

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "evaluation/profiles/pilot.json").read_bytes()
)


def test_repeatability_counts_all_attempts():
    runs = [
        {
            "sheet": s,
            "replicate": i + 1,
            "pass": ok,
            "version": "same",
            "mode": "initial",
            "budget_usd": 2,
            "policy": "v1",
        }
        for s, results in [
            ("A", [True, True, True]),
            ("B", [False, True, False]),
            ("C", [False, False, False]),
        ]
        for i, ok in enumerate(results)
    ]
    r = repeatability(runs, 3)
    assert r["pass_at_1"] == r["pass_power_k"] == 1 / 3 and r["pass_at_k"] == 2 / 3
    assert r["mean_trial_success"] == 4 / 9
    assert repeatability(runs[:-1], 3)["incomplete"] == ["C"]
    for extra in [runs[0], runs[0] | {"version": "new"}]:
        with pytest.raises(ValueError):
            repeatability(runs + [extra], 3)


def test_cluster_resampling():
    pairs = [dict(sheet=f"s{i}", city=f"c{i % 5}", old=0, new=i / 10) for i in range(9)]
    r = cluster_delta(pairs)
    assert r["cities"] == 5 and r["sheets"] == 9 and r["mean_delta"] == 0.4
    assert r["ci95"][0] < 0.4 < r["ci95"][1]
    assert cluster_delta(pairs) == r
    assert cluster_delta(pairs[:4])["ci95"] is None
    with pytest.raises(ValueError):
        cluster_delta(pairs * 2)


def example(i):
    return dict(
        city=f"City-{i % 5}",
        sheet=str(i),
        scan_sha256=f"{i:064x}",
        year=1899,
        split="test",
        source="blind",
        used_for_tuning=False,
        empty=i < 5,
    )


def test_evidence_minimums_are_not_publication():
    records = [example(i) for i in range(35)]
    assert validate_split(records) == {"test": 35}
    limits = CONFIG["release_requirements"]
    assert not release_evidence(records, limits)["review_eligible"]
    report = release_evidence(
        records, limits, blind=True, workstudy=True, timing_count=35, min_repeats=3
    )
    assert report["review_eligible"] and "release" not in report
    assert not release_evidence([], limits)["review_eligible"]


@pytest.mark.parametrize(
    "patch", [{"split": "dev"}, {"source": "assisted"}, {"used_for_tuning": True}]
)
def test_reject_city_leakage_and_tuning(patch):
    with pytest.raises(ValueError):
        validate_split([example(0), example(5) | patch])


def test_cost_cannot_mask_quality_or_missing_measurements():
    x = CONFIG["comparison"]
    base = {
        "iou": dict(old=0.95, new=0.945),
        "boundary_f1_5": dict(old=0.67, new=0.66),
        "api_usd": dict(old=2, new=1.8),
        "paired_machine_s": dict(old=1, new=1.1),
        "no_new_severe_defect": True,
    }
    assert trial_decision(base, x)["status"] == "candidate"
    assert trial_decision(base | {"iou": dict(old=0.95, new=0.944)}, x)["status"] == "fail"
    assert trial_decision(base | {"no_new_severe_defect": False}, x)["status"] == "fail"
    assert trial_decision(base | {"paired_machine_s": None}, x)["status"] == "incomplete"
    assert trial_decision(base | {"api_usd": dict(old=2, new=2)}, x)["status"] == "fail"


def test_unit_cost_charges_every_failed_attempt():
    a = dict(
        state="approved",
        created=0,
        ready=3,
        updated=3,
        decided=8,
        spent=250_000_000,
        pending=0,
        revision=1,
    )
    b = a | dict(state="failed", ready=None, decided=None, revision=0)
    assert cohort([a, b])["api_per_accepted_usd"] == 0.5
    assert cohort([a, b])["completion"] == 0.5
    assert cohort([a, b | {"pending": 900}])["api_per_accepted_usd"] is None
    assert cohort([a, b | {"state": "queued"}])["api_per_accepted_usd"] is None


def test_repeat_detector_filters_checkpoints_and_distinct_renders():
    from streetops.metrics import diagnostics

    def event(kind, **data):
        return {"kind": kind, "data": data}

    def valid(k):
        return event("tool_valid", step=k, tool="source", input_sha256="x")

    e = [
        event("claimed"),
        valid("a"),
        valid("b"),
        event("rendered"),
        valid("c"),
        event("claimed"),
        event("checkpoint_reused", step="a"),
        valid("a"),
        valid("d"),
        event("tool_rejected", step="sheet.1.0"),
        event("model", step="sheet.1.1", spent=114000000),
    ]
    stats = diagnostics(e)
    assert stats["repeated_valid_inputs"] == 1 and stats["repeat_fraction"] == 0.25
    assert stats["repair_attempts"] == 1 and stats["repair_api_usd"] == 0.114
    assert diagnostics(e + [event("model", step="sheet.1.1", spent=None)])["repair_api_usd"] is None


def test_release_counts_physical_cases_not_trials():
    with pytest.raises(ValueError, match="Duplicate"):
        validate_split([example(9), example(9)])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_split([example(9), example(10) | {"scan_sha256": example(9)["scan_sha256"]}])
    with pytest.raises(ValueError, match="reference class"):
        validate_split([example(9) | {"source": "adjudicated_empty"}])
