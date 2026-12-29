"""V2.1 survey memory. Synthetic tiles and scripted tool calls only."""

import json

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from PIL import Image

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.contracts import Observation, load_inventory
from streetops.provider import ProviderFailure
from streetops.source_v2 import MAX_ZOOMS
from streetops.survey_geometry import SurveyBatch, SurveyMemory


def street(check=None):
    return dict(
        id="oak",
        bank_a=[[0, 40], [80, 39], [179, 40]],
        bank_b=[[0, 80], [179, 80]],
        check_box=check,
    )


def note(*roads, tile="x0_y0"):
    return dict(
        tile_id=tile,
        roads=list(roads),
        observation="Parallel banks.",
        nonroad="Yards.",
        edge="Open.",
    )


def answer(name, **args):
    return dict(name=name, arguments=args)


def survey(*roads):
    return answer("record_source_batch", observations=[note(*roads)])


def detail(*boxes):
    return answer(
        "view_source_details",
        regions=[dict(box=box, question="Which bank continues?") for box in boxes],
    )


def submit(inv):
    return answer(
        "submit_roads", roads=inv["roads"], exclusions=[], aliases=[], dismissed=[], unresolved=[]
    )


class Script:
    def __init__(self, *actions):
        self.actions = iter(actions)
        self.turns = []
        self.log = []
        self.agent = VisionAgent(
            Image.new("RGB", (180, 120), "white"),
            self,
            lambda k, d, *rest: self.log.append((k, d)),
            lambda: None,
            street_policy="evidence",
        )

    def call(self, step, instructions, content, tools, max_tokens, *, allowed):
        self.turns.append(
            dict(
                step=step,
                guide=instructions,
                parts=list(content),
                tools=tools,
                limit=max_tokens,
                allowed=allowed,
            )
        )
        return next(self.actions)

    def run(self, route="source_v21"):
        return self.agent.run("initial", route)


def test_opt_in_only(monkeypatch):
    monkeypatch.delenv("STREETOPS_SURVEY_GEOMETRY", raising=False)
    assert not Settings.load().survey_geometry
    monkeypatch.setenv("STREETOPS_SURVEY_GEOMETRY", "1")
    assert Settings.load().survey_geometry
    with pytest.raises(ValueError, match="standalone"):
        Script().agent.run("max", "source_v21")


def test_identical_views_and_renderer_when_evidence_is_clear(inventory):
    a = Script(survey("oak"), submit(inventory))
    b = Script(survey(street()), submit(inventory))
    old = a.run("source_v2")
    new = b.run()
    assert np.array_equal(old[1], new[1]) and old[0] == new[0] == load_inventory(new[0], (180, 120))
    assert old[4] is new[4] is None
    for x, y in zip(a.turns, b.turns, strict=True):
        assert (
            x["guide"] == y["guide"] and x["allowed"] == y["allowed"] and x["limit"] == y["limit"]
        )
        assert x["tools"][1:] == y["tools"][1:] and x["tools"][0] != y["tools"][0]
    assert a.turns[0]["parts"] == b.turns[0]["parts"]
    assert b.turns[0]["tools"] == b.turns[1]["tools"]
    receipt = json.loads(b.turns[1]["parts"][-1]["text"])
    assert receipt["saved_observations"][0]["roads"] == [street()]
    assert "pending_checks" not in receipt
    assert all(isinstance(t, Observation) for t in b.agent.notes)
    schema = b.turns[0]["tools"][0]["parameters"]
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(survey(street())["arguments"])
    assert dict(b.log)["survey_geometry"] == dict(points=5, paired=1, targets=0)


def test_partial_views_cannot_clear_a_target_and_one_box_can_cover_two(inventory):
    target = [42, 27, 107, 85]
    another = [55, 47, 95, 70]
    item = street(target)
    script = Script(
        survey(item, street(another)),
        detail([10, 21, 59, 99], [59, 21, 130, 99]),
        detail([42, 27, 107, 85]),
        submit(inventory),
    )
    script.run()
    assert [t["allowed"] for t in script.turns] == [
        ["record_source_batch"],
        ["view_source_details"],
        ["view_source_details"],
        ["submit_roads", "view_source_details"],
    ]
    pending = json.loads(script.turns[2]["parts"][-2]["text"])["pending_checks"]
    assert [q["box"] for q in pending] == [target, another]
    assert "pending_checks" not in json.loads(script.turns[3]["parts"][-2]["text"])
    assert [d for k, d in script.log if k == "survey_views"] == [
        dict(exposed=0, pending=2),
        dict(exposed=2, pending=0),
    ]


def test_shared_target_has_all_ids_and_does_not_create_missing_banks():
    a = street([0, 0, 100, 80])
    b = dict(a, id="elm", bank_a=[], bank_b=[])
    batch = SurveyBatch.model_validate(survey(a, b)["arguments"])
    batch.validate_windows({"x0_y0": [0, 0, 180, 120]}, (180, 120))
    memory = SurveyMemory()
    memory.record(batch)
    assert memory.receipt(1) == {"pending_checks": [dict(roads=["elm", "oak"], box=a["check_box"])]}
    assert batch.observations[0].roads[1].bank_a == [] and len(memory.points) == 5
    assert SurveyMemory().receipt(1) == {}


def test_no_roads_no_spurious_detail():
    a = Script(survey(), submit({"roads": []}))
    result = a.run()
    assert not result[1].any() and len(a.turns) == 2
    assert dict(a.log)["survey_geometry"] == dict(paired=0, points=0, targets=0)


def test_last_round_does_not_erase_or_silently_confirm_an_open_target(inventory):
    target = [120, 20, 159, 100]
    a = Script(
        survey(street(target)),
        *(detail([i, 1, 40, 90]) for i in range(MAX_ZOOMS)),
        submit(inventory),
    )
    a.run()
    assert a.turns[-1]["allowed"] == ["submit_roads"]
    meta = json.loads(a.turns[-1]["parts"][-2]["text"])
    assert meta["unseen_at_limit"] == [dict(roads=["oak"], box=target)]
    assert meta["detail_rounds_remaining"] == 0
    assert dict(a.log)["survey_views"] == dict(exposed=0, pending=1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(bank_a=[[181, 12]]),
        dict(bank_b=[[-1, 10]]),
        dict(bank_a=[], bank_b=[], check_box=None),
        dict(check_box=[0, 0, 0, 99]),
        dict(check_box=[0, 0, 181, 120]),
        dict(bank_b=[[3.5, 9]]),
    ],
)
def test_rejected_geometry_never_enters_survey(bad, inventory):
    invalid = survey(dict(street([5, 5, 60, 50]), **bad))
    a = Script(invalid, survey(street()), submit(inventory))
    a.run()
    assert a.turns[1]["step"] == "sheet.0.1"
    assert dict(a.log)["survey_geometry"] == dict(paired=1, points=5, targets=0)
    assert len(a.agent.notes) == 1


def test_bad_window_and_repeated_call_bound():
    r = street()
    q = SurveyBatch.model_validate(survey(r)["arguments"])
    with pytest.raises(ValueError, match="displayed tile"):
        q.validate_windows({"x0_y0": [15, 0, 180, 120]}, (180, 120))
    bad = survey(dict(r, bank_b=[[1000, 101]]))
    with pytest.raises(ProviderFailure, match="Two invalid"):
        Script(bad, bad).run()
