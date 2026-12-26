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
