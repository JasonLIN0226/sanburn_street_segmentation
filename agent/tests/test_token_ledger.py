import json

import pytest

from scripts.token_ledger import ledger
from streetops.config import MODEL, USD


def receipt(step="sheet.0.0", **changes):
    usage = dict(
        model=MODEL,
        input_tokens=100,
        cached_tokens=60,
        cache_write_tokens=30,
        cache_write_30m_tokens=28,
        output_tokens=11,
        reasoning_tokens=7,
    )
    usage.update(changes)
    return dict(
        step=step,
        state="done",
        usage=usage,
        spent=216_000,
        result={"name": "record_source_batch", "arguments": "private pixels"},
    )


def test_every_paid_attempt_counts_once():
    invalid = dict(receipt(), state="invalid", result=None)
    report = ledger(
        [
            invalid,
            receipt(),
            receipt("sheet.0.1"),
            receipt("geometry_review.0"),
            receipt("repair.0"),
            dict(receipt("sheet.1.0"), state="refused", spent=0, usage=None),
        ]
    )
    assert report["total"] == 5 * 216_000 / USD
    assert [c["phase"] for c in report["calls"]] == [
        "unclassified",
        "source",
        "source",
        "review",
        "repair",
    ]
    assert "private" not in json.dumps(report)
    c = report["calls"][1]
    assert c["tokens"] == dict(
        ordinary=10, read=60, write_30m=28, write_12h=2, output=11, visible=4, reasoning=7
    )
    assert sum(c["usd"].values()) == pytest.approx(c["total"])


def test_loop_correction_is_a_separate_paid_call():
    rows = [receipt(step) for step in ("sheet.5.0", "retrace.sheet.5.1")]
    for r in rows:
        r["result"]["name"] = "submit_roads"
    report = ledger(rows)
    assert [c["phase"] for c in report["calls"]] == ["trace", "trace"]
    assert report["total"] == 2 * 216_000 / USD


def test_unspecified_reasoning_never_becomes_zero():
    r = receipt()
    del r["usage"]["reasoning_tokens"]
    c = ledger([r])["calls"][0]
    assert c["tokens"]["visible"] is c["tokens"]["reasoning"] is None
    assert c["tokens"]["output"] == 11


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [receipt(), receipt()],
        [dict(receipt(), spent=0)],
        [dict(receipt(), state="unknown")],
        [receipt(model="other")],
        [receipt(reasoning_tokens=12)],
        [receipt(cached_tokens=80)],
        [receipt(cache_write_30m_tokens=31)],
        [receipt(input_tokens=272001)],
        [receipt("private data")],
    ],
)
def test_fail_closed(rows):
    with pytest.raises(ValueError):
        ledger(rows)
