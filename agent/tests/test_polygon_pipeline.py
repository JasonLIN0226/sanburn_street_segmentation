"""Exercise the registered compact path on a synthetic scan with no provider or labels."""

import pytest
from PIL import Image, ImageDraw

from streetops.agent import VisionAgent
from streetops.contracts import load_inventory


class ScanTools:
    def __init__(self, blank):
        self.blank = blank
        self.calls = []

    def call(self, step, guide, content, tools, max_tokens, **kwargs):
        self.calls.append(step)
        name = tools[0]["name"]
        if step == "survey.0":
            assert name == "remember_map"
            data = dict(landmarks=[], regions=[])
        elif step == "sheet.0.0":
            assert name == "trace_map"
            data = dict(roads=[], exclusions=[], unresolved=[])
            if not self.blank:
                data["roads"].append(
                    dict(
                        name="Broad",
                        evidence="Printed banks running east to west",
                        polygon=[[10, 230, 1], [900, 230, 1], [900, 480, 1], [10, 480, 1]],
                    )
                )
                data["exclusions"].append(
                    dict(
                        polygon=[[410, 120], [446, 120], [446, 605], [410, 605]],
                        radius=2,
                        evidence="An apparent interruption",
                    )
                )
        else:
            assert step == "repair.0" and name == "decide_polygons"
            assert len(tools) == 1 and max_tokens == 1536
            assert sum(v["type"] == "input_image" for v in content) == 4
            data = dict(
                votes=[
                    dict(target=2, verdict="building", fact="Visible enclosure."),
                    dict(target=1, verdict="street", fact="Same open lane on both sides."),
                ]
            )
        return dict(name=name, arguments=data)


def execute(guard, blank=False, *, wide=False):
    img = Image.new("RGB", (960, 740), "ivory")
    if not blank:
        draw = ImageDraw.Draw(img)
        for y in [230, 480]:
            draw.line((10, y, 900, y), fill="black", width=3)
        draw.rectangle(
            [671, 296, 825 if wide else 778, 390], fill="salmon", outline="black", width=6
        )
    events = {}
    gateway = ScanTools(blank)
    agent = VisionAgent(
        img,
        gateway,
        lambda k, v, *args: events.update({k: v}),
        lambda: None,
        guard=guard,
        memory="atlas",
        trim_overlap=True,
        street_policy="evidence",
    )
    inventory, mask, _, _, _ = agent.run("initial", "compact")
    assert load_inventory(inventory, img.size) == inventory
    return events, mask, gateway.calls


@pytest.mark.parametrize(
    "guard", ["hybrid", "stencil", "adjudicate", "local_review", "bank_review"]
)
def test_blank_stays_blank_without_vote(guard):
    events, mask, calls = execute(guard, blank=True)
    assert not mask.any() and calls == ["survey.0", "sheet.0.0"]
    assert "frontage" in events and "passages" in events
    assert ("repair" in events) == (guard != "hybrid")
    assert not events.get("repair", {}).get("edits")


def test_joint_repair_uses_one_vote_and_the_original_coordinates():
    events, mask, calls = execute("bank_review")
    assert calls == ["survey.0", "sheet.0.0", "repair.0"]
    assert events["focus_deferred"]["reason"] == "paint_only"
    assert mask.shape == (740, 960) and mask[350, 423] and not mask[340, 719]
    decisions = events["repair"]["decisions"]
    assert [q["verdict"] for q in decisions] == ["street", "building"]
    actions = events["repair"]["edits"]
    assert [q["action"] for q in actions] == ["add", "remove"]
    assert all(
        t["outcome"] == "applied" and t["polygon"] == v["edit"]["polygon"]
        for t, v in zip(actions, decisions, strict=True)
    )
    assert sum(t["pixels"] for t in actions) < 0.1 * mask.size


def test_cumulative_edit_limit_can_veto_an_affirmative_vote():
    events, mask, calls = execute("bank_review", wide=True)
    assert calls.count("repair.0") == 1
    r = events["repair"]
    assert [v["verdict"] for v in r["decisions"]] == ["street", "building"]
    assert [v["outcome"] for v in r["edits"]] == ["applied", "area"]
    assert r["edits"][1]["pixels"] == 0
    assert mask[350, 423] and mask[340, 719]
