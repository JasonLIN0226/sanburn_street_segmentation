"""Regression checks for full-map matching and comparison exports."""

import json

import numpy as np
import pytest
from PIL import Image

from scripts import verify_comparison
from scripts.grade_exits import evaluate, support
from scripts.verify_comparison import margin_checks, verify_sheet
from streetops.masks import digest


def test_margin_only_changes_which_matches_count():
    gt = np.zeros((200, 200), bool)
    gt[8:10, 90:110] = True
    pred = np.zeros_like(gt)
    pred[10:12, 90:110] = True
    gt[140:165, 70:90] = True
    pred[140:165, 70:90] = True
    void = np.zeros_like(gt)
    scores, delta = evaluate(pred, gt, void, np.zeros_like(gt, dtype=np.uint16), [])
    checks = margin_checks(pred, gt, void, delta)
    assert checks["0"] == scores["supported"]
    assert checks["5"]["extra"] == 0
    assert checks["5"]["predicted"] > checks["5"]["reviewed"] > 0
    assert checks["5"]["tolerant_f1"] == 1
    with pytest.raises(ValueError):
        margin_checks(pred, gt, void, delta, [50])
    with pytest.raises(ValueError):
        margin_checks(pred, gt, void, delta[:40])


def test_offline_comparison_rejects_tampered_files(tmp_path, monkeypatch):
    src = tmp_path / "scan.jpg"
    Image.new("RGB", (200, 200)).save(src)
    img = np.zeros((200, 200), bool)
    Image.fromarray(img).save(tmp_path / "gt.png")
    Image.fromarray(img).save(tmp_path / "A00.png")
    Image.fromarray(img).save(tmp_path / "void.png")
    v, owner, info = support(img, [])
    metrics, _ = evaluate(img, img, v, owner, [])
    entry = dict(key="test", source_sha256=digest(src), sha256=digest(tmp_path / "gt.png"))
    areas = dict(native=[200, 200], grid=[200, 200], buildings=[], streets=[], nonstreet=[])
    probe = dict(
        buildings=0,
        building_hits=0,
        streets_passed=0,
        streets=0,
        nonstreet=0,
        nonstreet_hits=0,
        links=[],
        building_coverage=[],
    )
    arm = dict(mask=digest(tmp_path / "A00.png"), probes=probe, **metrics)
    case = dict(key="test", source=digest(src), support=info, areas=areas, arms={"A00": arm})
    (tmp_path / "score.json").write_text(json.dumps(case))
    monkeypatch.setattr(verify_comparison, "reference_mask", lambda *_: img)
    monkeypatch.setattr(verify_comparison, "reference_roads", lambda *_: [])
    args = (tmp_path, entry, None, None)
    result = verify_sheet(*args, ["A00"])
    assert result["A00"]["3"]["empty_false_alarm"] is False
    with pytest.raises(ValueError, match="Unknown version"):
        verify_sheet(*args, ["../A00"])
    Image.fromarray(~img).save(tmp_path / "A00.png")
    with pytest.raises(ValueError, match="Prediction mask changed"):
        verify_sheet(*args, ["A00"])


def test_three_generation_evidence_recomputes_from_anonymous_cases():
    from datetime import datetime
    from pathlib import Path
    from statistics import mean

    from streetops.config import EFFORT, MODEL

    root = Path(__file__).resolve().parents[1]
    versions = {q["name"]: q for q in json.loads((root / "evaluation/versions.json").read_bytes())}
    d = json.loads((root / "evaluation/reports/sol-a10-a12.json").read_bytes())
    assert (d["model"], d["effort"]) == (MODEL, EFFORT)
    assert d["primary"] == "A12" and d["baseline"] == "A08"
    assert datetime.fromisoformat(d["selector_locked_utc"]) < datetime.fromisoformat(
        d["reference_unsealed_utc"]
    )
    assert set(d["arms"]) == {"A08", "A10", "A11", "A12"}
    for key, q in d["arms"].items():
        assert q["workflow"] == versions[key]["source_only"]["workflow"]
        assert q["commit"] == versions[key]["commit"]
    for k, sha in d["offline_grader_sha256"].items():
        assert digest(root / "scripts" / k) == sha
    assert d["large_sheet_routing_smoke_only"] == 1
    money = d["budget"]
    total = sum(q["charged"] for q in d["ledger"].values())
    assert total == pytest.approx(money["batch_usd"])
    assert money["previous_usd"] + total == pytest.approx(money["cumulative_usd"])
    assert money["cumulative_usd"] + money["remaining_usd"] == pytest.approx(money["total_cap"])
    assert total < money["batch_cap"] and not money["pending_usd"]
    assert sum(q["calls"] for q in d["ledger"].values()) == money["calls"]
    assert d["ledger"]["stress-dev"]["failed"] == 1
    billed = 0
    for group, n in [("development", 10), ("holdout", 14)]:
        g = d[group]
        cases = g["cases"]
        assert len(cases) == len({q["case"] for q in cases}) == n
        before = sum(q["arms"]["A11"]["severe"] for q in cases)
        assert before == g["severe_before_focus"]["n"]
        assert (
            g["severe_before_focus"]["target32"] <= g["severe_before_focus"]["anchor32"] <= before
        )
        for name, arm in g["primary"].items():
            rows = [q["arms"][name] for q in cases]
            assert sum(q["segments"] for q in cases) == arm["segments"]
            assert sum(q["links"] for q in cases) == arm["corridors"]
            assert sum(q["building_boxes"] for q in cases) == arm["boxes"]
            assert sum(q["screen_hits"] for q in rows) == g["screen"]["hits"][name]
            positive = [v for v in rows if v["f1"] is not None]
            assert len(positive) == arm["nonempty"]
            for key in ["f1", "iou", "miss", "extra"]:
                actual = mean(v[key] for v in positive)
                assert actual == pytest.approx(arm[key], abs=2e-9)
                if key != "iou":
                    assert actual == pytest.approx(g["sensitivity"]["0"][name][key], abs=2e-9)
            for k, target in [
                ("passed", "covered"),
                ("severe", "severe"),
                ("passed_links", "links"),
                ("building_hits", "hits"),
            ]:
                assert sum(v[k] for v in rows) == arm[target]
            assert sum(v["first_usd"] for v in rows) == pytest.approx(arm["usd"])
            assert mean(v["first_s"] for v in rows) == pytest.approx(arm["seconds"])
            assert [sum(v["tokens"][i] for v in rows) for i in (0, 1)] == [
                arm["in_tokens"],
                arm["out_tokens"],
            ]
            billed += sum(v["increment_usd"] for v in rows)
        for kind, field in (("miss", "lost"), ("extra", "spill")):
            move = g["pixel_changes_A12_vs_A08"][kind]
            for name, action in (("A08", "fixed"), ("A12", "added")):
                assert move["shared"] + move[action] == g["primary"][name][field]
                assert 0 <= move["largest_" + action] <= move[action]
        for pair, result in g["paired"].items():
            new, old = (g["primary"][a] for a in pair.split("-"))
            for k in ["seconds", "usd"]:
                assert new[k] / old[k] - 1 == pytest.approx(result[k]["ratio"], abs=2e-9)
            assert new["f1"] - old["f1"] == pytest.approx(result["f1"]["mean"], abs=2e-9)
            for k in ("severe", "hits", "covered", "links"):
                t = result["changes"][k]
                assert new[k] - old[k] == t["new"] - t["lost"]
    assert billed + d["ledger"]["stress-dev"]["charged"] == pytest.approx(total)
    h = d["holdout"]
    assert sum(c["unseen_city"] for c in h["cases"]) == 6
    assert h["primary"]["A12"]["focus"] == {"declined": 5} and h["focus_masks_changed"] == 0
    for item in h["cases"]:
        for k in (
            "f1",
            "iou",
            "miss",
            "extra",
            "passed",
            "severe",
            "building_hits",
            "passed_links",
        ):
            assert item["arms"]["A11"][k] == item["arms"]["A12"][k]
