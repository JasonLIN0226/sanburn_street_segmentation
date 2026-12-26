"""Keep development feedback in the offline fit and out of inference."""

import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from conftest import SyntheticPlanner, as_sketch
from PIL import Image

from scripts.learn_review import fit, render_checks, select, signals
from streetops.agent import VisionAgent, policy
from streetops.artifacts import submit
from streetops.config import Settings
from streetops.masks import digest
from streetops.store import Store
from streetops.worker import run_one


def test_signals_ignore_paper_minor_offsets_and_tiny_islands():
    before = np.zeros((500, 500), np.uint8)
    before[150:220, 100:200] = before[320:400, 300:370] = 1
    after = before.copy()
    after[0:50, :] = after[80:90, 100:110] = after[145:150, 100:200] = 1
    assert not any(signals(before, after, (500, 500)).values())
    after[150:220, 200:280] = after[100:180, 350:410] = 1
    after[320:400, 300:370] = 0
    assert signals(before, after, (500, 500)) == dict(
        detached=4800, extension=65 * 70, removed=5600
    )


def test_cross_city_evidence_gates_not_area():
    def row(group, d=0, e=0, r=0):
        return dict(group=group, cells=dict(detached=d, extension=e, removed=r))

    a = row("a", d=99999, e=99999, r=99999)
    assert select([a, a, row("b")]) == []
    assert select([a, row("b", e=4)]) == ["coverage"]
    assert select([a, row("c", r=1)]) == ["access"]
    keys = select([row("x", d=2), row("y", e=3, r=1)])
    assert keys == ["coverage", "access"]
    assert render_checks(keys).strip() == policy("review_checks")


def test_fit_excludes_city_and_hash_before_touching_labels(tmp_path):
    src = tmp_path / "source.png"
    Image.new("RGB", (300, 300)).save(src)
    example = dict(
        group="alpha",
        source=src.name,
        source_sha256=digest(src),
        native_wh=[300, 300],
        review="verified_edit",
        before="absent.png",
    )
    path = tmp_path / "manifest.json"

    def attempt(rows):
        path.write_text(
            json.dumps(dict(holdout_groups=["beta"], holdout_sources=["forbidden"], training=rows))
        )
        return fit(path)

    for change, error in [
        (dict(group="beta"), "Held-out group"),
        (dict(group="Beta "), "canonical"),
        (dict(group="another", source_sha256="forbidden"), "held-out source"),
        (dict(group="another"), "Repeated"),
    ]:
        with pytest.raises(ValueError, match=error):
            attempt([example, dict(example, **change)])
    with pytest.raises(ValueError, match="Unverified"):
        attempt([dict(example, review="prediction")])
    for tag in ("before", "after"):
        f = tmp_path / (tag + ".png")
        im = Image.new("L", (300, 300))
        if tag == "after":
            im.paste(255, (50, 50, 100, 100))
        im.save(f)
        example[tag] = f.name
        example[tag + "_sha256"] = digest(f)
    assert attempt([example])[0]["cells"]["detached"] == 2500
    with pytest.raises(ValueError, match="Approval"):
        attempt([dict(example, review="verified_approval")])
    with pytest.raises(ValueError, match="mask mismatch"):
        attempt([dict(example, after_sha256="bad")])


def test_paired_modes_change_only_static_checks(inventory):
    sample = Image.new("RGB", (180, 120), "white")
    logs = []
    sent = []

    class Fake:
        def call(self, step, guide, content, tools, limit, *, allowed):
            assert allowed is None
            sent.append((step, guide, content, tools, limit))
            if step == "survey.0":
                assert guide == policy("select")
                return dict(
                    name="remember_map",
                    arguments=dict(
                        landmarks=[dict(kind="street", at=[16, 30], evidence="private landmark")],
                        regions=[dict(box=[10, 10, 150, 100], question="private question")],
                    ),
                )
            assert guide == policy("trace")
            return dict(name="trace_map", arguments=as_sketch(inventory))

    for mode in ["off", "rules"]:
        used = VisionAgent(
            sample, Fake(), lambda k, v, *rest: logs.append((k, v)), lambda: None, memory=mode
        ).compact()
        assert "private" not in json.dumps(used)
    assert sent[0] == sent[2]
    assert sent[1][:2] == sent[3][:2] and sent[1][3:] == sent[3][3:]
    plain, augmented = sent[1][2], sent[3][2]
    assert plain[1:] == augmented[1:] and len(plain) == 5
    h = json.loads(augmented[0]["text"])
    assert h.pop("review_checks") == policy("review_checks").splitlines()
    assert h == json.loads(plain[0]["text"]) == dict(native_wh=[180, 120])
    assert "private question" not in json.dumps([sent, logs])
    assert "private landmark" not in json.dumps([sent, logs])
    m = [v for k, v in logs if k == "sheet_memory"]
    assert m[0]["views_sha256"] == m[1]["views_sha256"]
    assert [v["checks"] for v in m] == [0, 2]


def test_mode_is_bound_at_submission(live, scan, inventory, monkeypatch):
    monkeypatch.setenv("STREETOPS_MEMORY", "rules")
    settings = Settings.load(data=live.settings.data, compact=True, live=True)
    assert settings.memory == "rules"
    with pytest.raises(ValueError, match="STREETOPS_MEMORY"):
        replace(settings, memory="unknown")
    job = submit(
        Store(settings), BytesIO(scan), "sample", "initial", "test", "rules1", confirm=True
    )
    worker = Store(replace(settings, memory="off"))
    assert run_one(worker, job, gateway_factory=SyntheticPlanner(inventory)) == "review"
    assert worker.revision(job)["meta"]["memory"] == "rules"


def test_matching_disjointness_and_charges():
    """Reproduce rates and two independent bills from redacted first-revision receipts."""
    from statistics import mean

    from scripts.build_scorecard import load
    from streetops.config import USD
    from streetops.provider import cost

    trial = load("trials/sol-a05.json")
    report = load("reports/sol-a05.json")
    assert trial == report["trial"]
    dev = trial["development"]
    old = load("trials/sol-a04.json")["sample"]
    assert len(dev["evidence"]) == dev["reviewed"] == 17
    assert select(dev["evidence"]) == dev["checks"]
    assert set(trial["sample"]).isdisjoint(old)
    groups = {v["group"] for v in trial["cases"]}
    assert len(groups) == 3 and groups.isdisjoint(v["group"] for v in dev["evidence"])
    assert len({v["source_sha256"] for v in trial["cases"]}) == 3
    arms = ["off", "rules"]
    charges = 0
    total_by_arm = {key: [] for key in arms}
    for sheet, order, case in zip(report["sheets"], trial["order"], trial["cases"], strict=True):
        assert sorted(order) == arms
        first, second = [sheet["arms"][arm] for arm in order]
        assert first["first"] and not second["first"]
        assert first["views_sha256"] == second["views_sha256"]
        assert first["signatures"]["sheet.0.0"] != second["signatures"]["sheet.0.0"]
        assert "survey.0" in first["signatures"] and "survey.0" not in second["signatures"]
        selection = 0
        for arm in order:
            entry = sheet["arms"][arm]
            g = entry["grade"]
            total_by_arm[arm].append(entry)
            assert g["site_checks"]["core"]["sites"] == case["building_samples"]
            assert g["site_checks"]["street"]["sites"] == case["street_samples"]
            for channel, (kind, denom) in enumerate(
                [("missed", "reviewed"), ("extra", "predicted")]
            ):
                assert sum(r[arm][channel] for r in sheet["regions"]) == g[kind]
                assert g[("miss_rate", "extra_rate")[channel]] == pytest.approx(g[kind] / g[denom])
                part = sheet[kind + "_partition"]
                assert part["common"] + part[arm + "_only"] == g[kind]
            receipt = entry["usage"]
            billed = 0
            for step in receipt["steps"]:
                if step["state"] == "refused":
                    assert not step["nanodollars"]
                    continue
                assert step["state"] == "done"
                nanodollars = cost(
                    dict(
                        input_tokens=step["input_tokens"],
                        output_tokens=step["output_tokens"],
                        input_tokens_details=dict(
                            cached_tokens=step["read"],
                            cache_write_tokens=step["write_30m"] + step["write_12h"],
                            cache_write_tokens_details=dict(
                                ttl_30m_tokens=step["write_30m"], ttl_12h_tokens=step["write_12h"]
                            ),
                        ),
                    )
                )
                assert nanodollars == step["nanodollars"]
                billed += nanodollars
                if step["step"].startswith("survey."):
                    assert entry["first"]
                    selection += nanodollars
            assert billed / USD == receipt["usd"] <= trial["job_cap_usd"]
            charges += billed
            assert entry["selector_usd"] == selection / USD > 0
            assert entry["standalone_usd"] == (billed + (0 if entry["first"] else selection)) / USD
            sec = receipt["seconds"] + (
                0 if entry["first"] else first["selector_seconds"] - entry["lookup_seconds"]
            )
            assert entry["standalone_seconds"] == pytest.approx(sec, abs=0.00001)
    assert charges / USD == report["actual_usd"] <= trial["cap_usd"]
    assert report["spent_to_date_usd"] == pytest.approx(trial["starting_usd"] + charges / USD)
    assert report["spent_to_date_usd"] + report["available_usd"] == pytest.approx(
        trial["global_budget_usd"]
    )
    for arm, entries in total_by_arm.items():
        total = report["total"][arm]
        for field in ("standalone_usd", "standalone_seconds", "miss_rate", "extra_rate", "iou"):
            assert total[field] == pytest.approx(
                mean((e if field in e else e["grade"])[field] for e in entries)
            )
        for kind in ("missed", "extra", "predicted", "reviewed"):
            assert total[kind] == sum(e["grade"][kind] for e in entries)
        for name, num in total["edits"].items():
            assert num == sum(e["grade"]["review_edits"][name] for e in entries)
        for cat, counts in total["sites"].items():
            for name, num in counts.items():
                assert num == sum(e["grade"]["site_checks"][cat][name] for e in entries)
    assert {(r["edge_pct"], r["tolerance_px"]) for r in report["sensitivity"]} == {
        (edge, tol) for edge in [5, 10, 15] for tol in [0, 10, 15, 20]
    }
