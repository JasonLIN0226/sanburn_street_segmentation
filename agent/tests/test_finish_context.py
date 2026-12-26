"""Synthetic intersections and exits. No externally sourced scans or calls."""

import copy

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.a03.context import finish_context
from scripts.a03.outlets import Mouth, separated
from streetops.contracts import load_inventory
from streetops.render import render


def road(name, points, fixed, link=None):
    out = dict(
        id=name,
        name=name,
        polygon=points,
        fixed_edges=fixed,
        evidence="Printed corners",
        continuation="Verify the other side",
        obstacles=[],
        exits=[],
        radius=8,
    )
    if link is not None:
        out["inferred_edges"] = [dict(index=link, via="junction")]
    return out


def inventory(roads):
    tile = dict(
        roads=[r["id"] for r in roads],
        observation="Observed corners",
        nonroad="Yard",
        edge="Check cut",
    )
    return dict(roads=roads, exclusions=[], unresolved=[], tiles={"x0_y0": tile})


def loose_end(width, missing=False):
    im = Image.new("RGB", (1120, 555), "white")
    pen = ImageDraw.Draw(im)
    pen.line((100, 140, 1020, 140), fill="black", width=3)
    tip = 270 if width else 165
    outline = [[100, 140], [1020, 140], [1020, tip], [970, tip]]
    # An uncertain shortcut closes a street without returning along the second bank.
    main = road("main", outline, [1, 3], 3)
    near = road("near", [[900, 270], [945, 270], [945, 475], [900, 475]], [0, 2])
    x = 520 if width else 200
    far = road("far", [[x - 50, 270], [x, 270], [x, 485], [x - 50, 485]], [0, 2])
    if not missing:
        pen.line((x, 270, 900, 270), fill="black", width=3)
        if width:
            pen.line((340, 270, x - 50, 270), fill="black", width=3)
    return im, inventory([main, near, far])


def orient(im, inv, turn, reverse):
    for r in inv["roads"]:
        n = len(r["polygon"])
        if reverse:
            r["polygon"].reverse()
            r["fixed_edges"] = [(n - 2 - i) % n for i in r["fixed_edges"]]
            for m in r.get("inferred_edges", []):
                m["index"] = (n - 2 - m["index"]) % n
        # The tagged closing edge need not be the last edge in the ring.
        r["polygon"] = r["polygon"][2:] + r["polygon"][:2]
        r["fixed_edges"] = [(i - 2) % n for i in r["fixed_edges"]]
        for m in r.get("inferred_edges", []):
            m["index"] = (m["index"] - 2) % n
    for _ in range(turn):
        for r in inv["roads"]:
            r["polygon"] = [[y, im.width - 1 - x] for x, y in r["polygon"]]
        im = im.transpose(Image.Transpose.ROTATE_90)
    return im, inv


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("width", [False, True])
def test_recover_return_only_between_supported_corners(turn, reverse, width):
    im, inv = orient(*loose_end(width), turn, reverse)
    source = copy.deepcopy(inv)
    done, counts = finish_context(im, inv)
    assert inv == source
    assert counts == dict(banks=1, outlets=0, held=0)
    assert done["roads"][1:] == inv["roads"][1:]
    main = done["roads"][0]
    assert sum(q["via"] == "width" for q in main["inferred_edges"]) == int(width)
    mask = np.rot90(render(im, done)[0], -turn)
    assert mask[217, 764] and not mask[305, 753]
    assert not mask[111, 325]
    if width:
        assert mask[230, 136] and not mask[230, 73]
    assert load_inventory(done, im.size) == done
    again, s = finish_context(im, done)
    assert done == again and not any(s.values())


@pytest.mark.parametrize(
    "kind", ["empty", "missing_anchor", "no_return", "excluded", "too_many", "ambiguous"]
)
def test_no_autofill_for_insufficient_or_ambiguous_evidence(kind):
    im, inv = loose_end(kind == "no_return", missing=kind == "empty")
    if kind == "missing_anchor":
        inv["roads"].pop()
        inv["tiles"]["x0_y0"]["roads"].pop()
    if kind == "no_return":
        ImageDraw.Draw(im).rectangle((297, 248, 484, 283), fill="white")
    if kind == "excluded":
        inv["exclusions"].append(
            dict(
                polygon=[[536, 200], [661, 200], [667, 248], [530, 248]], radius=0, evidence="Yard"
            )
        )
    if kind == "too_many":
        inv["unresolved"] = [
            dict(id=f"held-{k}", evidence="Existing", box=None) for k in range(200)
        ]
    if kind == "ambiguous":
        for r in copy.deepcopy(inv["roads"][1:]):
            r["id"] += "-outer"
            r["polygon"] = [[x, y + 70] for x, y in r["polygon"]]
            inv["roads"].append(r)
            inv["tiles"]["x0_y0"]["roads"].append(r["id"])
        ImageDraw.Draw(im).line((200, 340, 900, 340), fill="black", width=3)
    result, counts = finish_context(im, inv)
    assert result["roads"] == inv["roads"] and not counts["banks"]
    assert counts["held"] == int(kind != "too_many")


def mouths(kind="open"):
    im = Image.new("RGB", (800, 600), "#dedede")
    draw = ImageDraw.Draw(im)
    if kind != "blank":
        draw.rectangle((740, 0, 799, 599), fill="#363636")
    roads = []
    for index, y in enumerate([50, 250, 450]):
        if kind == "single" and index != 0:
            continue
        x = 380 if index == 1 else 620
        for off in [0, 100]:
            draw.line((80, y + off, x, y + off), fill="black", width=3)
        roads.append(road(f"r{index}", [[80, y], [x, y], [x, y + 100], [80, y + 100]], [1, 3], 3))
    inv = inventory(roads)
    if kind == "fence":
        draw.line((510, 250, 510, 350), fill="black", width=3)
    if kind == "held":
        inv["unresolved"].append(dict(id="projection-0", evidence="Held", box=[350, 232, 795, 384]))
    if kind == "one_flank":
        inv["roads"].pop()
        inv["tiles"]["x0_y0"]["roads"].pop()
    return im, inv


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("reverse", [True, False])
def test_observed_mouths_bracket_a_long_extension(turn, reverse):
    im, inv = orient(*mouths(), turn, reverse)
    done, counts = finish_context(im, inv)
    assert counts == dict(outlets=3, banks=0, held=0)
    assert len(done["unresolved"]) == 3
    for old, new in zip(inv["roads"], done["roads"], strict=True):
        assert len(new["exits"]) == 1 and len(new["polygon"]) == 6
        assert all(p in new["polygon"] for p in old["polygon"])
        assert sum(t["via"] == "frame" for t in new["inferred_edges"]) == 2
    mask = np.rot90(render(im, done)[0], -turn)
    assert mask[300, 649] and not mask[300, 770] and not mask[415, 633]
    assert load_inventory(done, im.size) == done


@pytest.mark.parametrize("kind", ["single", "one_flank", "blank", "held", "fence"])
def test_no_exit_from_single_mouth_barrier_or_previously_held_projection(kind):
    im, inv = mouths(kind)
    done, _ = finish_context(im, inv)
    assert not done["roads"][min(1, len(done["roads"]) - 1)]["exits"]


def test_crossing_projections_are_both_dropped():
    def make_edge(j, x):
        rect = np.float32([[x, 0], [x + 50, 0], [x + 50, 50], [x, 50]])
        return Mouth(str(j), 0, "south", [], 50, 50, 1, True, rect)

    a, b, c = make_edge(1, 0), make_edge(2, 25), make_edge(3, 100)
    assert separated([a, b, c]) == [c]
    assert separated([c, b, a]) == [c]


def test_ordinary_inventory_is_unchanged(inventory, scan):
    import io

    image = Image.open(io.BytesIO(scan))
    result, counts = finish_context(image, inventory)
    assert inventory == result and not any(counts.values())


def test_local_postprocessor_verifies_parent_and_never_overwrites_it(tmp_path):
    import json

    from scripts.finish_context import finish
    from streetops.masks import digest, load_mask
    from streetops.surface import inner_surface

    src = tmp_path / "initial"
    src.mkdir()
    new = tmp_path / "candidate"
    im, inv = loose_end(True)
    im.save(src / "source.png")
    (src / "inventory.json").write_text(json.dumps(inv))
    Image.new("L", im.size, 0).save(src / "mask.png")
    with pytest.raises(ValueError, match="do not reproduce"):
        finish(src, new)
    assert not new.exists()
    mask = inner_surface(im, render(im, inv, trace_banks=True)[0], inv)[0]
    Image.fromarray(mask).save(src / "mask.png")
    checks = {p.name: digest(p) for p in src.iterdir()}
    meta = finish(src, new)
    assert not meta["new_model_calls"] and meta["counts"]["banks"] == 1
    assert meta["parent"] == checks == {p.name: digest(p) for p in src.iterdir()}
    assert np.array_equal(load_mask(new / "mask.png"), load_mask(new / "labelme.json"))
    assert np.count_nonzero(load_mask(new / "mask.png")) > np.count_nonzero(mask)
    with pytest.raises(FileExistsError):
        finish(src, new)


def test_grouped_draft_keeps_trace_and_disables_boston_finish(monkeypatch):
    from scripts.a03.agent import VisionAgent
    from streetops.contracts import inventory_plan

    im, inv = loose_end(True)
    plan, notes = inventory_plan(inv)
    events = []
    agent = VisionAgent(im, None, lambda k, d, *rest: events.append((k, d)), lambda: None)
    agent.tiles = [{"id": str(i)} for i in range(9)]
    agent.notes = notes
    monkeypatch.setattr(agent, "grouped_source", lambda rounds: ([], 3))
    monkeypatch.setattr(agent, "call", lambda *args: plan)
    revised = agent.compact()
    assert any(k == "print_verified" for k, _ in events)
    assert all(k != "context_verified" for k, _ in events)
    assert all(not x["id"].startswith("context-check-") for x in revised["unresolved"])
    assert revised["roads"][0]["polygon"] == inv["roads"][0]["polygon"]
