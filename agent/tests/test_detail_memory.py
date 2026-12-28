from random import Random

import pytest

from streetops.continuation import Parent
from streetops.contracts import Details
from streetops.detail_memory import area, fresh_strip
from streetops.provider import text


def test_native_strip_retains_requested_pixels():
    rng = Random(40)
    for _ in range(500):
        a, b = rng.randrange(1000), rng.randrange(1000)
        w, h = rng.randrange(800, 1800), rng.randrange(800, 1800)
        box = [a, b, a + w, b + h]
        side = rng.randrange(4)
        prior = box.copy()
        prior[side] = box[side % 2] + (w, h)[side % 2] // 2
        sent, parent = fresh_strip(box, [prior])
        assert parent == prior
        assert area(sent) <= 0.8 * area(box)
        assert max(sent[0], prior[0]) < min(sent[2], prior[2])
        assert max(sent[1], prior[1]) < min(sent[3], prior[3])
        assert area(sent) + area(prior) - 128 * (h, w)[side % 2] == area(box)
        assert all(
            min(sent[i], prior[i]) == box[i] and max(sent[i + 2], prior[i + 2]) == box[i + 2]
            for i in (0, 1)
        )


@pytest.mark.parametrize(
    "previous",
    [
        [],
        [[0, 0, 1000, 1000]],
        [[0, 0, 500, 999]],
        [[0, 0, 300, 1000]],
        [[100, 0, 900, 1000]],
        [[0, 0, 950, 1000]],
    ],
)
def test_abstain(previous):
    assert fresh_strip([0, 0, 1000, 1000], previous) is None


@pytest.mark.parametrize("fault", ["none", "prior", "box", "request", "question"])
def test_validate_delta(fault):
    prior = [0, 0, 600, 1400]
    box = [0, 0, 1000, 1000]
    image = dict(type="input_image", detail="high")
    content = [text(dict(native=fault != "prior", box=prior)), image]
    body = dict(
        model="m",
        reasoning={},
        tools=[],
        parallel_tool_calls=False,
        input=[dict(role="developer"), dict(content=content)],
    )
    ask = Details(regions=[dict(box=box, question="curve")])
    call = dict(name="view_source_details", arguments=ask.model_dump_json(), call_id="c")
    parent = Parent.capture(body, {"id": "p"}, call, dict(input_tokens=300, output_tokens=30))
    sub, _ = fresh_strip(box, [prior])
    if fault == "box":
        sub[0] += 1
    if fault == "request":
        box[0] += 1
    content.extend(
        [
            text(
                dict(
                    native=True,
                    box=sub,
                    requested_box=box,
                    previous_native_box=prior,
                    question="changed" if fault == "question" else "curve",
                )
            ),
            image,
        ]
    )
    if fault == "none":
        assert parent.followup(body)[0]["input"][0]["output"] == content[2:]
    else:
        with pytest.raises(ValueError):
            parent.followup(body)


def test_cost_gate():
    from scripts.audit_draft_cost import audit

    rows = [
        dict(
            version="trial",
            sheet="one",
            step=f"sheet.{i}" if i < 3 else "geometry_review.0",
            name=name,
            input_tokens=110,
            cached_tokens=100,
            writes=10,
            output_tokens=4,
            reasoning=2,
            dollars="0.000075",
        )
        for i, name in enumerate(
            ["record_source_batch", "view_source_details", "submit_roads", "review_geometry"]
        )
    ]
    result = audit(rows, "trial", 0.2)
    assert result["sheets"] == 1
    assert result["free_zoom_and_drawing_input"] == pytest.approx(0.00019)
    for invalid in [[], rows[:-1], rows + rows]:
        with pytest.raises(ValueError):
            audit(invalid, "trial", 0.2)
    rows[0]["dollars"] = "0.000001"
    with pytest.raises(ValueError):
        audit(rows, "trial", 0.2)
