"""Cross-check fixed local connectivity and spill tests against the online trial."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "evaluation"


def test_grouped_crossings_and_ends_use_the_same_untouched_masks():
    report = json.loads((ROOT / "reports/boston-a038.json").read_bytes())
    previous = json.loads((ROOT / "reports/boston-a0373.json").read_bytes())
    spec = report["trial"]
    audit = spec["link_audit"]
    assert spec["tip_audit"]["sha256"] == previous["trial"]["tip_audit"]["sha256"]
    assert spec["sample"] == ["13L", "13R", "14R"]
    assert sorted(spec["order"]) == spec["live_sample"] == spec["sample"]
    assert sum(audit["counts"]) == 14 and sum(audit["controls"]) == 7
    assert set(report["summary"]) == {"Archive", "A03.6.1", "A03.7.3", "A03.8"}
    for label, summary in report["summary"].items():
        votes = []
        controls = []
        tips = []
        for i, key in enumerate(spec["sample"]):
            flags = report["connections"][key][label]
            row = report["sheets"][key][label]
            stops = report["ends"][key][label]
            assert len(stops) == spec["tip_audit"]["counts"][i]
            tips.append(stops)
            assert len(flags["connected"]) == audit["counts"][i]
            assert len(flags["clear"]) == audit["controls"][i]
            assert flags["clear"] == [amount <= 0.1 for amount in flags["coverage"]]
            assert flags["kind"] == report["connections"][key]["Archive"]["kind"]
            votes.extend(zip(flags["kind"], flags["connected"], strict=True))
            controls.extend(flags["clear"])
            if label != spec["name"]:
                baseline = previous["sheets"][key][label]
                assert row == {k: v for k, v in baseline.items() if k != "audit"}
                assert stops == previous["ends"][key][label]
                continue
            spans = row["audit"]["inferred_edges"]
            assert set(spans) == {"junction", "width", "frame"} and sum(spans.values()) > 0
            final = row["audit"]["pre_render"]["fresh_render"]
            assert final["iou"] == pytest.approx(row["iou"])
            assert final["f1"] == pytest.approx(row["bf15"])
            assert final["examined"] == sum(row["probes_correct"])
            assert final["links"] == flags["connected"] and final["controls"] == flags["clear"]
        for kind in ("junction", "width", "frame"):
            subset = [linked for category, linked in votes if category == kind]
            assert summary[kind] == [sum(subset), len(subset)]
        assert sum(p for _, p in votes) == summary["connected"]
        assert sum(controls) == summary["clear"]
        assert sum(group.count("stop") for group in tips) == summary["all_stops"]
        assert (tips[0][:2] + tips[1] + tips[2][2:]).count("stop") == summary["free_stops"]
