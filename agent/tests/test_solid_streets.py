"""Current street policy, new tool inputs and legacy inventory compatibility."""

import pytest
from conftest import as_sketch
from jsonschema import Draft202012Validator
from PIL import Image
from pydantic import ValidationError

from streetops.agent import TOOLBOX, VisionAgent, policy
from streetops.contracts import function_tool
from streetops.self_review import REVIEW_TOOLS
from streetops.sketch import Sketch


@pytest.mark.parametrize(
    "role",
    [
        "survey",
        "select",
        "trace",
        "read",
        "plan",
        "review",
        "inspect_coverage",
        "propose_repairs",
        "check_repairs",
    ],
)
def test_shared_rule_from_survey_to_final_check(role):
    guide = policy(role)
    assert guide.count("both sides have solid printed street boundaries") == 1
    assert "Stop where either side ends or becomes dashed." in guide
    assert "interior dashed utility does not disqualify" in guide
    assert "width-supported missing banks" not in guide
    assert "infer just the missing stretch" not in guide


@pytest.mark.parametrize("via", ["width", "frame", "junction"])
def test_only_junction_inferences_in_new_maps_and_edits(inventory, via):
    sketch = as_sketch(inventory)
    road = sketch["roads"][0]
    road["polygon"][1] = {"infer_from": [179, 40], "via": via}
    edit = {k: road[k] for k in ("name", "polygon", "evidence", "exits")}
    repairs = {"decisions": [dict(finding_id="x", observation="Inspect ends", edits=[edit])]}
    for name, table, value in [
        ("trace_map", TOOLBOX, sketch),
        ("propose_repairs", REVIEW_TOOLS, repairs),
    ]:
        schema = function_tool(name, *table[name])["parameters"]
        assert Draft202012Validator(schema).is_valid(value) == (via == "junction")
        model = table[name][0]
        if via == "junction":
            assert model.model_validate(value).model_dump() == value
        else:
            with pytest.raises(ValidationError):
                model.model_validate(value)
    # Offline A03 replays must still be able to read the earlier edge types.
    assert Sketch.model_validate(sketch).to_plan().roads[0].inferences() == {1: via}


def test_empty_sheet_remains_empty_when_a_survey_guess_is_rejected():
    class Stub:
        def call(self, step, *args, **kwargs):
            if step == "survey.0":
                guess = dict(kind="street", at=[40, 50], evidence="Name by a dashed line")
                return dict(name="remember_map", arguments=dict(landmarks=[guess], regions=[]))
            assert step == "sheet.0.0"
            return dict(name="trace_map", arguments=as_sketch(dict(roads=[])))

    source = Image.new("RGB", (180, 120), "white")
    agent = VisionAgent(source, Stub(), lambda *args: None, lambda: None)
    inv, mask, alerts, roads, _ = agent.run("initial", route="compact")
    assert not inv["roads"] and not mask.any() and not roads
    assert any(item["kind"] == "empty" for item in alerts)
