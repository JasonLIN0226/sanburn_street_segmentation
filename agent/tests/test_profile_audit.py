"""Offline profile comparisons cannot silently re-price a job or move the reference."""

import numpy as np
import pytest

from scripts.compare_profiles import Evaluation, call_measurements, project
from streetops.config import USD


def receipt():
    # 1000 regular, 1000 cached, 400 short and 200 long writes.
    spent = 1000 * 8000 + 1000 * 400 + 400 * 10000 + 200 * 20000 + 500 * 40000
    usage = dict(
        model="gpt-6.3-astra",
        input_tokens=2600,
        cached_tokens=1000,
        cache_write_tokens=600,
        cache_write_30m_tokens=400,
        output_tokens=500,
        reasoning_tokens=300,
        effort="medium",
    )
    return dict(
        requests=1,
        spent_usd=spent / USD,
        ready=10,
        metrics=dict(to_draft_s=5.6, rejected_tool_arguments=0),
        events=[
            dict(
                kind="model",
                data=dict(status="done", step="s", seconds=3, spent=spent, usage=usage),
            ),
            dict(kind="proposal", data=dict(step="s", tool="record_sheet")),
        ],
    )


def test_receipt_reconciles_and_never_adds_thinking_twice():
    j = receipt()
    u = call_measurements(j, "gpt-6.3-astra", "medium")
    assert u["reasoning_tokens"] == 300 and u["output_tokens"] == 500
    assert u["input_usd"] == 0.0164 and u["output_usd"] == 0.02
    assert u["usd"] == j["spent_usd"]
    assert u["regular"] == 1000 and u["steps"][0]["tool"] == "record_sheet"
    del j["events"][0]["data"]["usage"]["reasoning_tokens"]
    assert call_measurements(j, "gpt-6.3-astra", "medium")["reasoning_tokens"] is None


def test_receipt_must_match_actual_model_rate_effort_and_total():
    j = receipt()
    for model, effort in [("gpt-6.3-astra", "high"), ("gpt-6.2-sol", "medium")]:
        with pytest.raises(ValueError, match="mismatch"):
            call_measurements(j, model, effort)
    record = j["events"][0]["data"]
    for kind in ("tokens", "price", "pending", "total"):
        j = receipt()
        record = j["events"][0]["data"]
        if kind == "tokens":
            record["usage"]["reasoning_tokens"] = 501
        if kind == "price":
            record["spent"] += 1
        if kind == "pending":
            record["spent"] = None
        if kind == "total":
            j["spent_usd"] += 0.1
        with pytest.raises(ValueError):
            call_measurements(j, "gpt-6.3-astra", "medium")


def test_no_draft_preserves_attempt_cost_but_has_no_quality_measurement():
    j = receipt()
    j.update(ready=None, updated=32, created=12)
    j["metrics"]["to_draft_s"] = None
    j["events"][0]["data"]["status"] = "invalid"
    r = call_measurements(j, "gpt-6.3-astra", "medium")
    assert r["seconds"] is None and r["failed_seconds"] == 20 and r["usd"] == j["spent_usd"]


def test_rank_and_size_of_error_regions_are_frozen_at_the_control():
    a = np.zeros((180, 420), bool)
    a[:30] = 1
    ref = a.copy()
    for i in range(6):
        ref[70 : 150 - i, 10 + 68 * i : 60 + 68 * i] = 1
    historical = ref.copy()
    historical[12, 100] = 0
    bench = Evaluation(a, ref, historical)
    first = bench.grade(a)
    new = a.copy()
    new[70:, :68] = ref[70:, :68]
    new[0, :10] = 0
    new[-1, :40] = 1
    final = bench.grade(new)
    assert final["baseline_miss_areas"] == first["baseline_miss_areas"]
    assert final["top5_covered"] == first["baseline_miss_areas"][0]
    assert final["top5_area"] == sum(first["baseline_miss_areas"][:5])
    assert final["added_outside_reference"] == 40 and final["lost_in_reference"] == 10
    assert final["review_matched"] == final["review_changed"] == 1
    assert final["tp"] - first["tp"] == final["added_in_reference"] - 10
    with pytest.raises(ValueError, match="dimensions"):
        bench.grade(ref[1:])
    with pytest.raises(ValueError, match="alignment"):
        Evaluation(a, ref, historical[:-1])
    with pytest.raises(ValueError):
        project(a, (42, 42))


def test_reference_without_missing_pixels():
    mask = np.ones((100, 100), bool)
    q = Evaluation(mask, mask).grade(mask)
    assert q["top5_covered"] == q["top5_area"] == 0 and q["iou"] == 1
