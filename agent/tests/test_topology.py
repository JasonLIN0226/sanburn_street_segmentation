"""Counterexamples on the rendered union, independent of road and sheet IDs."""

import cv2
import numpy as np
import pytest

from streetops.stencil import _intact
from streetops.topology import cut, join, protected_ports


def empty():
    return np.zeros((256, 320), np.uint8)


def crossing():
    a = empty()
    a[100:146, 10:306] = 255
    a[16:222, 138:180] = 255
    return a


def test_diagonal_cut_and_tiny_neck_are_not_valid_streets():
    old = empty()
    old[90:160, 10:300] = 255
    corner = old.copy()
    corner[90:125, 145:165] = 0
    corner[125:160, 125:145] = 0
    assert _intact(old, corner)
    assert cut(old, corner) == "break"
    narrow = old.copy()
    narrow[90:158, 122:152] = 0
    assert _intact(old, narrow)
    assert cut(old, narrow) == "pinch"
    narrow[140:160, 122:152] = 255
    assert cut(old, narrow) is None


def test_loop_can_be_lost_while_the_component_count_stays_equal():
    loop = empty()
    cv2.rectangle(loop, (48, 35), (256, 197), 255, 30)
    opened = loop.copy()
    opened[5:72, 141:155] = 0
    assert _intact(loop, opened)
    assert cut(loop, opened) == "loop"
    # Opening a block and carving a new island cannot cancel in a global count.
    opened[170:186, 87:97] = 0
    assert cut(loop, opened, island=True) == "loop"
    island = loop.copy()
    island[30:38, 103:115] = 0
    assert cut(loop, island) == "loop"
    assert cut(loop, island, island=True) is None


def test_exit_port_survives_even_when_no_other_branch_is_broken():
    cross = crossing()
    lost = cross.copy()
    lost[:58] = 0
    exits = list(protected_ports([dict(exits=[dict(endpoints=[[138, 16], [179, 16]])])]))
    assert cut(cross, lost, ports=exits) == "exit"
    notch = cross.copy()
    notch[101:112, 102:122] = 0
    notch[100:102, 102:122] = 0
    assert cut(cross, notch, ports=exits) is None
    assert cut(notch, cross) == "mixed"


def link():
    old = empty()
    old[82:128, 16:95] = 255
    old[82:128, 232:312] = 255
    extra = old.copy()
    extra[82:128, 95:232] = 255
    return old, extra, [[[95, 82], [95, 127]], [[232, 82], [232, 127]]]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("turn", range(4))
def test_t_and_through_links_in_all_orientations(turn, reverse):
    old, new, ends = link()
    old[23:209, 232:260] = new[23:209, 232:260] = 255
    if reverse:
        ends = ends[::-1]
    ends = np.int32(ends)
    for _ in range(turn):
        ends = np.stack([ends[..., 1], old.shape[1] - 1 - ends[..., 0]], axis=-1)
        old, new = np.rot90(old), np.rot90(new)
    assert join(old, new, ends) is None
    offset = np.int32([1261, 2400])
    assert join(old, new, ends + offset, offset) is None
    assert join(old, new, ends[:1]) == "side_join"


def test_parallel_road_cannot_be_joined_by_accident():
    old, new, ends = link()
    old[43:82, 132:187] = new[43:82, 132:187] = 255
    assert join(old, new, ends) == "side_join"


def test_pinches_detached_and_fragmented_additions():
    old, new, ends = link()
    new[82:126, 150:160] = 0
    assert join(old, new, ends) == "pinch"
    new[126:128, 150:160] = 0
    assert join(old, new, ends) == "fragment"
    assert join(new, old, ends) == "mixed"
    old = empty()
    old[82:128, 16:95] = 255
    distinct = old.copy()
    distinct[80:102, 118:153] = 255
    assert join(old, distinct, ends[:1]) == "detached"
    old[82:127, 88:95] = 0
    old[82:128, :88] = 0
    assert join(old, distinct, ends[:1]) in ("thin_contact", "fragment")


def test_gap_can_complete_an_intentional_loop_without_filling_block():
    old, new, ends = link()
    for mask in [old, new]:
        mask[116:222, 26:66] = 255
        mask[116:222, 259:300] = 255
        mask[182:222, 26:300] = 255
    assert join(old, new, ends) is None
    filled = new.copy()
    filled[128:182, 66:259] = 255
    assert join(new, filled, ends) is not None


def test_network_focus_preserves_islands_and_requires_real_attachment():
    from streetops.topology import expansion

    a = crossing()
    b = a.copy()
    b[40:83, 92:168] = 255
    assert expansion(a, b) is None
    loose = b.copy()
    loose[200:229, 65:80] = 255
    assert expansion(a, loose) == "detached"
    old = empty()
    cv2.rectangle(old, (86, 42), (232, 190), 255, 14)
    filled = old.copy()
    filled[42:190, 86:232] = 255
    assert expansion(old, filled) == "island"


def test_keeps_the_actual_junction_mouth_and_deck_on_a_native_crop():
    from streetops.stencil import Link, apply

    old, new, ends = link()
    junction = list(
        protected_ports(
            [
                dict(
                    polygon=[[16, 82], [95, 82], [95, 127], [16, 127]],
                    inferred_edges=[dict(index=1, via="junction")],
                )
            ]
        )
    )
    shaved = old.copy()
    shaved[:, 88:95] = 0
    assert cut(old, shaved, ports=junction) == "exit"
    old[160:, :] = 255
    ring = [[90, 83], [238, 83], [238, 100], [90, 100]]
    link_edit = Link("add", "tangent", ring, ends, ring)
    protected = [
        dict(polygon=[[80, 82], [95, 82], [95, 127], [80, 127]], evidence="mapped overpass")
    ]
    out, log = apply(old, [link_edit], protected, [], strict=True)
    assert log[0]["outcome"] == "deck" and np.array_equal(out, old)


def test_a_second_route_cannot_hide_a_pinched_ring_or_entrance():
    old, new, ends = link()
    for mask in old, new:
        mask[116:222, 26:66] = 255
        mask[116:222, 259:300] = 255
        mask[182:222, 26:300] = 255
    pinched = new.copy()
    pinched[82:126, 145:161] = 0
    assert _intact(new, pinched)
    assert cut(new, pinched) == "pinch"
    # A five-pixel channel just behind a short overlap near the second
    # entrance survives in the raw mask. The other entrance remains wide.
    for mask in old, new:
        mask[82:123, 234:240] = 0
    assert join(old, new, ends) == "pinch"


def test_native_projection_has_identical_preview_and_commit_on_a_long_slant():
    from streetops.stencil import Link, _window, footprint

    full = np.zeros((1800, 1000), np.uint8)
    outer = [[91, 100], [228, 118], [626, 1605], [481, 1586]]
    short = [[91, 100], [228, 118], [295, 373], [155, 368]]
    edit = Link("add", "tangent", short, [outer[:2]], outer)
    region, origin = _window(short, full.shape)
    preview = footprint(edit, full, np.int32([0, 0]))
    assert np.count_nonzero(preview) > 10000
    assert np.array_equal(preview[region], footprint(edit, full[region], origin))
    native = np.zeros_like(full)
    cv2.fillPoly(native, [np.int32(outer)], 255)
    assert not np.any(preview & ~native)


def test_island_requires_clearance_and_explicit_building_semantics():
    from streetops.stencil import PolygonEdit, apply

    old = empty()
    old[40:211, 35:290] = 255
    island = PolygonEdit("remove", "closed_ink", [[112, 81], [132, 81], [132, 121], [112, 121]])
    accepted, log = apply(old, [island], [], [], strict=True)
    assert not accepted[100, 120] and log[0]["outcome"] == "applied"
    unchanged, log = apply(old, [island], [], [], strict=True, frontages=[0])
    assert np.array_equal(unchanged, old) and log[0]["outcome"] == "loop"
    unsafe = old.copy()
    unsafe[42:78, 112:136] = 0
    assert cut(old, unsafe, island=True) == "pinch"


@pytest.mark.parametrize(
    "word,permitted",
    [
        ("Approach, bridge at far end", True),
        ("Bridge over the warehouses", False),
        ("Elevated road", False),
        ("Deck past intersection", False),
        ("Viaduct", False),
        ("Rail underpass", False),
    ],
)
def test_a_bridge_reference_needs_local_frontage_evidence(word, permitted):
    from streetops.stencil import PolygonEdit, apply

    old = empty()
    old[65:191, 22:295] = 255
    roads = [dict(polygon=[[22, 65], [294, 65], [294, 190], [22, 190]], evidence=word)]
    edge = PolygonEdit("remove", "closed_ink", [[87, 35], [136, 35], [136, 89], [87, 89]])
    island = PolygonEdit("remove", "closed_ink", [[87, 95], [136, 95], [136, 131], [87, 131]])
    for test, options in [
        (edge, dict(preview=True)),
        (edge, dict(frontages=[0])),
        (edge, {}),
        (island, dict(frontages=[0])),
        (island, dict(preview=True)),
    ]:
        retained, log = apply(old, [test], roads, [], strict=True, **options)
        allow = permitted and test == edge and bool(options)
        assert (log[0]["outcome"] in ("applied", "eligible")) == allow
        assert np.array_equal(old, retained) == (not allow or bool(options.get("preview")))


def test_reproducible_rotated_edit_drill():
    from scripts.check_topology import measure

    observed = measure(4)
    assert len(observed["by_scenario"]) == 14
    old, new = (observed["results"][key] for key in ("baseline", "guarded"))
    assert old["unsafe_allowed"] > 0
    assert new["safe"] == new["unsafe"] == 28
    assert new["safe_allowed"] == new["safe"]
    assert new["unsafe_allowed"] == 0


def test_generated_scan_drill_keeps_usable_openings_and_avoids_walls():
    from scripts.check_topology import scan_stress

    scenarios = scan_stress(3)["by_scenario"]
    assert len(scenarios) == 5
    assert sum(row["unfitted_hits"] for row in scenarios.values()) == 9
    for name, row in scenarios.items():
        assert row["fitted_hits"] == row["accepted_hits"] == 0
        assert row["examples"] == row["usable"] == 3
        assert row["through"] == (0 if name == "central_block" else 3)


def test_one_component_is_not_enough_if_a_whole_branch_disappears_at_scale():
    # The wide remainder still has one connected core. The thin L-shaped
    # residual loses the entire other arm of the street under erosion.
    old = empty()
    old[30:189, 24:275] = 255
    after = old.copy()
    after[30:187, 29:164] = 0
    assert _intact(old, after)
    assert cut(old, after) == "pinch"
    before = empty()
    before[60:124, 25:92] = 255
    new = before.copy()
    new[60:124, 92:180] = 255
    new[18:60, 131:133] = 255
    assert join(before, new, [[[92, 60], [92, 123]]]) == "pinch"


def test_generated_shoulders_preserve_clearance_after_local_reconstruction():
    from scripts.check_topology import shoulder_stress

    rows = shoulder_stress(8)["results"]
    assert rows["neck_held"] == rows["neck_total"] == 8
    assert rows.get("shoulder_ok", 0) + rows["shoulder_recovered"] == rows["shoulder_total"]
    assert "neck_recovered" not in rows


def test_only_continuous_printed_wall_spans_are_fitted():
    from scripts.check_topology import span_stress

    rows = span_stress(8)["by_scenario"]
    assert rows["solid"]["fitted"] == rows["solid"]["trials"] == 8
    assert not rows["solid"].get("outside")
    for pattern in ("ink", "wash", "dash", "crossing"):
        assert rows[pattern]["held"] == rows[pattern]["trials"] == 8
    pair = rows["two_frontages"]
    assert pair["both"] == pair["trials"] == 8
    assert pair["fitted_sides"] == 16 and pair.get("crossed", 0) == 0
    assert pair["legacy_crossed"] > 0
