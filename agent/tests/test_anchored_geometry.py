"""Information and validation boundaries for native first drafts."""

import json

import jsonschema
import pytest
from PIL import Image

from streetops.agent import VisionAgent, policy
from streetops.config import Settings
from streetops.contracts import (
    Details,
    Observation,
    RetryTiles,
    check_plan,
    function_tool,
    native_details,
    tiles,
    validate_box,
)
from streetops.geometry_memory import SectionBatch, _tile_check
from streetops.sketch import (
    TAGGED_DESCRIPTION,
    InferredStart,
    Sketch,
    TaggedSketch,
)


def example(vertices):
    return dict(
        roads=[
            dict(
                id="road",
                name="Through street",
                polygon=vertices,
                evidence="Walls.",
                continuation="Crosses the panel.",
                obstacles=["Porch."],
                radius=9,
                exits=[
                    dict(
                        id="east",
                        evidence="Two tips.",
                        side="east",
                        endpoints=[[290, 80], [290, 130]],
                    )
                ],
            )
        ],
        exclusions=[
            dict(radius=0, evidence="Enclosed yard.", polygon=[[80, 84], [90, 88], [95, 85]])
        ],
        aliases=[dict(draft_id="other", road_id="road")],
        dismissed=[dict(id="yard", evidence="Enclosed.", box=[80, 85, 100, 115])],
        unresolved=[dict(id="gate", evidence="Unclear.", box=[115, 85, 120, 115])],
    )


def test_complete_road_record_survives_edge_encoding():
    obj = example(
        [
            [1, 80],
            [90, 80, 1],
            [90, 80, 2],
            [150, 80, 3],
            [180, 80, 4],
            [290, 80, 1],
            [290, 130],
            [1, 130, 1],
        ]
    )
    schema = function_tool("submit_roads", TaggedSketch, TAGGED_DESCRIPTION)
    jsonschema.validate(obj, schema["parameters"])
    full = Sketch[InferredStart].model_validate(
        example(
            [
                [1, 80],
                dict(fixed_from=[90, 80]),
                dict(infer_from=[90, 80], via="junction"),
                dict(infer_from=[150, 80], via="width"),
                dict(infer_from=[180, 80], via="frame"),
                dict(fixed_from=[290, 80]),
                [290, 130],
                dict(fixed_from=[1, 130]),
            ]
        )
    )
    expected = full.to_plan()
    plan = TaggedSketch.model_validate(obj).to_plan()
    assert plan == expected and plan.roads[0].fixed_edges == [1, 2, 3, 4, 6]
    assert plan.roads[0]._inferred == expected.roads[0]._inferred
    assert len(plan.roads[0]._inferred) == 3
    assert len(json.dumps(obj)) < len(json.dumps(full.model_dump()))


@pytest.mark.parametrize(
    "bad", [[], [8], [8, 9, 0], [8, 9, 5], [8, 9, -1], [8, 9, 2, 7], [8, 9, True], [8, 9, 1.5]]
)
def test_no_implicit_exit_or_unknown_marker(bad):
    with pytest.raises(ValueError):
        TaggedSketch.model_validate(example([[0, 0], [80, 3], bad])).to_plan()


def test_anchor_mode_preserves_review_inputs_and_ids(tmp_path):
    opt = dict(memory="anchored_geometry", guard="bank_alignment", street_policy="evidence")
    for options in (dict(trim_overlap=True), dict(compact=False), dict(guard="off")):
        with pytest.raises(ValueError):
            Settings(tmp_path, **(opt | options))
    agent = VisionAgent(Image.new("RGB", (300, 200)), None, None, None, **opt)
    for selected in (
        ["record_source_batch"],
        ["submit_roads", "view_source_details"],
        ["submit_roads"],
    ):
        guide, declared, allowed, tools = agent.instructions("sections", selected)
        assert allowed == selected
        assert declared == ["record_source_batch", "view_source_details", "submit_roads"]
        assert tools["record_source_batch"][0] is SectionBatch
        assert tools["submit_roads"][0] is TaggedSketch
        assert "infer_from" not in guide and "fixed_from" not in guide
        assert guide.startswith(policy("sections", "evidence").rsplit("\n\n", 1)[0])
    window = tiles(300, 200)
    note = dict(
        tile_id=window[0]["id"],
        roads=["promised"],
        observation="Frontages",
        nonroad="Courtyard",
        edge="Interior",
    )
    batch = SectionBatch.model_validate(
        dict(
            observations=[
                dict(
                    note,
                    protected=[[180, 40]],
                    sections=[dict(road_id="promised", a=[11, 30], b=[11, 80])],
                )
            ]
        )
    )
    batch.validate_tiles(window)
    plan = TaggedSketch(roads=[], aliases=[], dismissed=[], exclusions=[], unresolved=[]).to_plan()

    with pytest.raises(ValueError, match="every observed road"):
        check_plan(plan, [Observation(**note)], agent.source.size)


def detail_request(boxes):
    return Details.model_validate(
        dict(regions=[dict(box=b, question="Inspect pier.") for b in boxes])
    )


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("length", [2305, 2490, 3072])
def test_wide_detail_preserves_native_field(axis, length):
    box = [39, 61, 450, 515]
    box[axis + 2] = box[axis] + length
    before = detail_request([box, [9, 10, 65, 70]])
    first, second, unchanged = native_details(before, (4000, 4000)).regions
    assert before.regions[0].box == box
    assert unchanged == before.regions[1]
    assert first.question == second.question == before.regions[0].question
    for part in (first, second):
        validate_box(part.box, (4000, 4000), crop=True)
        assert part.box[1 - axis :: 2] == box[1 - axis :: 2]
    assert first.box[:2] == box[:2] and second.box[2:] == box[2:]
    assert first.box[axis + 2] == second.box[axis]


@pytest.mark.parametrize(
    "boxes",
    [
        [[0, 0, 2305, 2304]],
        [[0, 0, 3073, 90]],
        [[0, 0, 50, 4001]],
        [[51, 69, 5, 90]],
    ],
)
def test_no_silent_truncation_or_expansion_of_the_request_limit(boxes):
    with pytest.raises(ValueError):
        native_details(detail_request(boxes), (4000, 4000))


def test_no_lost_context_when_four_regions_expand_to_more_views():
    from copy import deepcopy

    from streetops.continuation import Parent
    from streetops.provider import text

    regions = detail_request(
        [[0, 0, 2380, 400], [8, 500, 500, 800], [600, 400, 1200, 500], [90, 90, 370, 210]]
    )
    views = native_details(regions, (3000, 3000))
    assert len(views.regions) == 5
    with pytest.raises(ValueError):
        Details.model_validate(views.model_dump())
    call = dict(name="view_source_details", arguments=regions.model_dump_json(), call_id="c")
    body = dict(
        model="m",
        reasoning={},
        tools=[],
        parallel_tool_calls=False,
        input=[dict(role="developer"), dict(content=[])],
    )
    p = Parent.capture(body, {"id": "r"}, call, dict(input_tokens=40, output_tokens=10))
    for r in views.regions:
        body["input"][1]["content"].extend(
            [text(dict(r.model_dump(), native=True)), dict(type="input_image", detail="high")]
        )
    payload, allowance = p.followup(body)
    assert len(payload["input"][0]["output"]) == 10 and allowance >= 5 * 16384
    wrong = deepcopy(body)
    wrong["input"][1]["content"][2] = body["input"][1]["content"][0]
    with pytest.raises(ValueError, match="fragments"):
        p.followup(wrong)
    with pytest.raises(ValueError):
        Parent.capture(
            dict(body, input=[body["input"][0], dict(content=[])]),
            {"id": "r"},
            dict(call, arguments="{}"),
            dict(input_tokens=40, output_tokens=10),
        ).followup(body)


def test_retry_merges_only_identified_windows_then_rechecks_everything():
    log = []
    windows = [dict(id="left", box=[0, 0, 300, 200]), dict(id="right", box=[300, 0, 600, 200])]

    def tile(k, x):
        return dict(
            tile_id=k,
            roads=["main"],
            sections=[dict(road_id="main", a=[x, 30], b=[x, 80])],
            observation="Two banks",
            nonroad="Buildings",
            edge="Continues",
            protected=[],
        )

    first = tile("left", 60)
    second = tile("right", 600)
    group = SectionBatch(observations=[first, second])
    replacement = SectionBatch(observations=[tile("right", 500)])
    check = _tile_check(windows, partial=True, log=lambda *args: log.append(args))
    with pytest.raises(RetryTiles, match="right"):
        check(group)
    for items in ([first], [first, tile("right", 375)], [second], [tile("right", 380)] * 2):
        with pytest.raises(ValueError):
            check(SectionBatch(observations=items))
    assert log == []
    done = check(replacement)
    assert done.observations == [group.observations[0], replacement.observations[0]]
    assert log[0][0] == "tile_correction" and log[0][1]["retained"] == 1
    for case, allow in (
        ([first, first], True),
        ([first], True),
        ([tile("left", 399), second], True),
        ([first, second], False),
    ):
        with pytest.raises(ValueError) as error:
            _tile_check(windows, partial=allow, log=None)(SectionBatch(observations=case))
        assert not isinstance(error.value, RetryTiles)


def test_corrected_batch_contributes_all_observations_to_planning():
    from streetops.geometry_memory import GeometryMemory

    events = []

    class Replies:
        def call(self, step, guide, parts, tools, cap, *, allowed):
            assert allowed == ["record_source_batch"]

            def tile(k, x):
                return dict(
                    tile_id=k,
                    roads=["main"],
                    sections=[],
                    observation="Two banks",
                    nonroad="Buildings",
                    edge="Continues",
                    protected=[[x, 25]],
                )

            if step == "sheet.0.0":
                notes = [tile("x0_y0", 9), tile("x96_y0", 2400)]
            else:
                assert step == "sheet.0.1"
                correction = json.loads(parts[-1]["text"])
                assert (
                    "only" in correction["instruction"]
                    and "x96_y0" in correction["validation_error"]
                )
                assert len(correction["previous_attempt"]["observations"]) == 2
                notes = [tile("x96_y0", 2392)]
            return dict(name=allowed[0], arguments=dict(observations=notes))

    agent = VisionAgent(
        Image.new("RGB", (2400, 110)),
        Replies(),
        lambda *args: events.append(args),
        lambda: None,
        memory="anchored_geometry",
        street_policy="evidence",
        guard="bank_alignment",
    )
    memory = GeometryMemory()
    content, _, _ = memory.collect(agent)
    assert memory.protected == {(9, 25), (2392, 25)}
    receipt = json.loads(content[-1]["text"])
    assert receipt["phase"] == "plan"
    assert [r["tile_id"] for r in receipt["saved_observations"]] == ["x0_y0", "x96_y0"]
    assert len([e for e in events if e[0] == "tile_correction"]) == 1


def test_shared_toolbox_keeps_standard_two_field_entries():
    from streetops.agent import TOOLBOX

    for name, (schema, description) in TOOLBOX.items():
        assert function_tool(name, schema, description)["name"] == name
