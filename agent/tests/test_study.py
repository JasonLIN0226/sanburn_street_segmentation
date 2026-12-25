"""Synthetic readings here test arithmetic only. They never enter any pilot report."""

import runpy
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[1]
study = runpy.run_path(str(root / "scripts" / "workstudy.py"))
audit = study["audit"]


def sample():
    records = []
    for period in [1, 2]:
        for i, arm in enumerate(study["ARMS"]):
            records.append(
                dict(
                    block="A",
                    period=str(period),
                    city="fixture",
                    sheet=str(period),
                    scan_sha256=str(period) * 64,
                    policy="1",
                    workflow="ctl",
                    arm=arm,
                    operator=str((period + i) % 2),
                    adjudicator="blind",
                    blind="1",
                    accepted="1",
                    critical_defects="0",
                    active_seconds=str(90 - 45 * i),
                    elapsed_seconds="120",
                    labor_usd=str(2 - i),
                    api_usd=str(0.1 * i),
                    compute_usd=".1",
                    storage_usd=".05",
                )
            )
    return records


def test_crossover_and_failed_work():
    assert (root / "evaluation/workstudy.csv").read_text().strip() == ",".join(study["FIELDS"])
    with pytest.raises(ValueError):
        audit([])
    x = sample()
    result = audit(x)
    assert result["active_time_saved_fraction"] == 0.5
    assert result["paired_active_seconds_delta"]["ci95"] is None
    assert result["arms"]["assisted"]["usd_per_accepted"] == pytest.approx(1.25)
    x[-1]["accepted"] = "0"
    mixed = audit(x)
    assert mixed["arms"]["assisted"]["usd_per_accepted"] == pytest.approx(2.5)
    assert mixed["active_time_saved_fraction"] is None
    x[1]["accepted"] = "0"
    assert audit(x)["arms"]["assisted"]["usd_per_accepted"] is None


@pytest.mark.parametrize(
    "patch",
    [
        {"labor_usd": "0"},
        {"active_seconds": ""},
        {"workflow": "mixed"},
        {"blind": "0"},
        {"operator": "1"},
        {"adjudicator": "1"},
        {"elapsed_seconds": "1"},
        {"city": "other"},
        {"critical_defects": "1"},
        {"api_usd": "nan"},
        {"api_usd": "-1"},
        {"scan_sha256": "2" * 64},
    ],
)
def test_refuse_unsupported_comparisons(patch):
    rows = sample()
    rows[1].update(patch)
    with pytest.raises(ValueError):
        audit(rows)
