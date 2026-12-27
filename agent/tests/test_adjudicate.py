from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.adjudicate import Option, approaches, crossings, inspect, review
from streetops.provider import UnusableToolOutput
from streetops.stencil import PolygonEdit, apply
from streetops.store import Limit


def fake(verdicts):
    image = Image.new("RGB", (960, 740), "ivory")
    called = []
    events = []

    def call(step, policy, inputs, tools, budget):
        called.append(step)
        assert step == "repair.0" and len(tools) == 1 and budget <= 1536
        assert tools[0]["name"] == "decide_polygons"
        assert all(i["type"] in ("input_text", "input_image") for i in inputs)
        assert "coordinates" in policy
        if isinstance(verdicts, Exception):
            raise verdicts
        votes = [
            dict(target=n + 1, verdict=v, fact="Visible printed line.")
            for n, v in enumerate(verdicts)
        ]
        return dict(name="decide_polygons", arguments=dict(votes=votes))

    return SimpleNamespace(
        source=image,
        gateway=SimpleNamespace(call=call),
        check=lambda: None,
        log=lambda *args: events.append(args),
        calls=called,
        events=events,
    )


def conflict():
    mask = np.zeros((740, 960), np.uint8)
    mask[230:481, 10:900] = 255
    cut = np.int32([[410, 120], [446, 120], [446, 605], [410, 605]])
    old = mask.copy()
    cv2.fillPoly(mask, [cut], 0)
    return mask, [cut], [old]


def test_only_candidate_ids_are_reviewed_and_both_signs_commit():
    agent = fake(["street", "building"])
    mask, cuts, before = conflict()
    ImageDraw.Draw(agent.source).rectangle(
        [671, 296, 825, 390], fill="salmon", outline="black", width=6
    )
    result, edits, decisions = inspect(agent, mask, dict(roads=[]), cuts, before, [])
    assert [d["verdict"] for d in decisions] == ["street", "building"]
    assert [e["outcome"] for e in edits] == ["applied", "applied"]
    assert edits[0]["reviewed_exclusion"] == 0
    assert result[350, 423] and not result[340, 719]
    assert mask[340, 719] and not mask[350, 423]
    assert agent.calls == ["repair.0"] and agent.events[-1][0] == "tool_valid"


@pytest.mark.parametrize(
    "votes,state",
    [
        (["keep"], "keep"),
        (["uncertain"], "uncertain"),
        (["building"], "invalid"),
        (["street", "keep"], "invalid"),
        (Limit("cap"), "budget"),
        (UnusableToolOutput("bad vote"), "invalid"),
    ],
)
def test_no_exclusion_override_without_valid_explicit_street_vote(votes, state):
    agent = fake(votes)
    mask, cuts, before = conflict()
    result, edits, decisions = inspect(agent, mask, dict(roads=[]), cuts, before, [])
    assert np.array_equal(mask, result) and not edits and decisions[0]["verdict"] == state


def test_override_is_specific_to_one_exclusion_and_one_geometry():
    mask, cuts, before = conflict()
    edit = next(crossings(before, mask, cuts, lambda: None)).edit
    assert apply(mask, [edit], [], cuts)[1][0]["outcome"] == "excluded"
    assert apply(mask, [edit], [], cuts * 2, overrides={0: 0})[1][0]["outcome"] == "excluded"
    bad = PolygonEdit("add", "paired_caps", edit.polygon)
    with pytest.raises(ValueError):
        apply(mask, [bad], [], cuts, overrides={0: 0})


def test_empty_and_symbol_only_masks_skip_review():
    agent = fake([])
    assert not review(agent, None, [])
    mask = np.zeros((740, 960), np.uint8)
    assert not inspect(agent, mask, dict(roads=[]), [], [], [])[2]
    mask[100:450, :] = 255
    ImageDraw.Draw(agent.source).ellipse(
        [500, 200, 558, 258], fill="#71bee4", outline="black", width=4
    )
    assert not inspect(agent, mask, dict(roads=[]), [], [], [])[2]
    assert not agent.calls


def test_only_single_cut_pale_passage_hypotheses_can_reopen():
    mask, cuts, _ = conflict()
    q = dict(
        barrier=False,
        support=0.93,
        face=0.56,
        tint=0.01,
        length=250,
        width=35,
        banks=[[410, 225], [446, 225], [446, 490], [410, 490]],
    )
    (option,) = approaches(mask, [q], cuts)
    assert isinstance(option, Option) and option.exclusion == 0
    assert not list(approaches(mask, [q], cuts * 2))
    for field, value in [
        ("barrier", True),
        ("support", 0.5),
        ("face", 0.01),
        ("tint", 0.5),
        ("length", 40),
    ]:
        assert not list(approaches(mask, [{**q, field: value}], cuts))
