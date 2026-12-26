"""Independent visual review of an immutable first draft. No reference or parent replies."""

from __future__ import annotations

import hashlib
import time
from math import ceil
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .contracts import (
    Box,
    Exclusion,
    Exit,
    Id,
    Model,
    Point,
    Text,
    check_plan,
    exact_ids,
    inventory_plan,
    validate_box,
)
from .masks import fingerprint
from .provider import overview, pixels, text
from .render import _simple_change, alert, exclusion_mask, overlay, render
from .sketch import FixedStart, JunctionStart, Sketch, SketchRoad
from .surface import inner_surface


class TileCheck(Model):
    tile_id: Id
    observation: Text


class Finding(Model):
    id: Id
    action: Literal["add", "remove"]
    evidence: Text
    box: Box


class Inspection(Model):
    tiles: list[TileCheck] = Field(min_length=1, max_length=12)
    findings: list[Finding] = Field(max_length=8)
    cautions: list[Text] = Field(max_length=8)


class Edit(Model):
    name: Id
    polygon: list[Point | FixedStart | JunctionStart] = Field(min_length=3, max_length=64)
    evidence: Text
    exits: list[Exit] = Field(max_length=4)


class Proposal(Model):
    finding_id: Id
    observation: Text
    edits: list[Edit] = Field(max_length=2)


class Repairs(Model):
    decisions: list[Proposal] = Field(min_length=1, max_length=4)


class Check(Model):
    patch_id: Id
    keep: bool
    evidence: Text


class Checks(Model):
    decisions: list[Check] = Field(min_length=1, max_length=4)


REVIEW_TOOLS = {
    "inspect_coverage": (
        Inspection,
        "Compare each image pair and locate missing or extra street surfaces.",
    ),
    "propose_repairs": (
        Repairs,
        "Propose local edits in the requested direction, or decline the finding.",
    ),
    "check_repairs": (Checks, "Keep or withhold each edit based on its rendered footprint."),
}


def _views(source, tinted, box, tag, limit):
    for image, view in [(source, "source"), (tinted, "candidate")]:
        crop = image.crop(box)
        crop.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        yield from pixels(crop, dict(id=tag, view=view, native_box=box, display_wh=list(crop.size)))


def _windows(box):
    """Split a long corridor along its length with common context at the seams."""
    x, y, u, v = box
    horizontal = u - x > v - y
    length = max(u - x, v - y)
    count = min(4, ceil(length / 2304))
    for i in range(count):
        a = max(0, i * length // count - 80)
        b = min(length, (i + 1) * length // count + 80)
        yield [x + a, y, x + b, v] if horizontal else [x, y + a, u, y + b]


def _request(agent, role, n, content, validate):
    agent.log("stage", {"phase": role, "batch": n}, "visual_review")
    return agent.call(f"self.{role}.{n}", role, content, [role], 6144, validate)


def _inspect(agent, tinted):
    ids = [t["id"] for t in agent.tiles]
    content = [
        text(dict(native_wh=list(agent.source.size), required_tile_ids=ids)),
        *agent.index,
        *overview(tinted, "blue = first draft"),
    ]
    for t in agent.tiles:
        content.extend(_views(agent.source, tinted, t["box"], t["id"], 1152))

    def validate(obj):
        exact_ids([t.tile_id for t in obj.tiles], ids)
        labels = [f.id for f in obj.findings]
        exact_ids(labels, set(labels))
        for item in obj.findings:
            validate_box(item.box, agent.source.size)
            x, y, u, v = item.box
            if min(u - x, v - y) > 3072:
                raise ValueError(
                    "Narrow the shorter side of each inspection region to at most 3072 native pixels"
                )

    agent.log(
        "review_memory",
        dict(
            mode=agent.memory,
            checks=agent.memory == "review",
            guide_sha256=hashlib.sha256(
                agent.instructions("inspect_coverage", ["inspect_coverage"])[0].encode()
            ).hexdigest(),
            views_sha256=fingerprint(content),
        ),
    )
    result = _request(agent, "inspect_coverage", 0, content, validate)
    agent.log("reviewed", dict(ids=ids, candidate=1, regions=[f.box for f in result.findings]))
    return result


def _roads(draft, repairs, findings):
    """Convert local proposals into signed layers. Original inventory entries remain immutable."""
    exact_ids([q.finding_id for q in repairs.decisions], findings)
    taken = {r.id for r in draft.roads}
    entries = []
    for decision in repairs.decisions:
        finding = findings[decision.finding_id]
        x, y, u, v = finding.box
        cutting = finding.action == "remove"
        stem = "removal" if cutting else "addition"
        for obj in decision.edits:
            if cutting and (obj.exits or any(not isinstance(p, list) for p in obj.polygon)):
                raise ValueError("Cuts require only [x,y] vertices and an empty exits array")
            name = next(f"{stem}-{i}" for i in range(len(taken) + 1) if f"{stem}-{i}" not in taken)
            taken.add(name)
            road = SketchRoad(
                id=name,
                radius=5 if cutting else 8,
                obstacles=[],
                continuation=decision.observation,
                **obj.model_dump(),
            )
            layer = (
                Sketch(roads=[road], exclusions=[], aliases=[], unresolved=[], dismissed=[])
                .to_plan()
                .roads[0]
            )
            if any(not (x <= a < u and y <= b < v) for a, b in layer.polygon):
                raise ValueError(
                    f"{finding.id} polygon must be inside its native box {finding.box}, right and bottom exclusive"
                )
            for e in layer.exits:
                if not e.endpoints or any(p not in layer.polygon for p in e.endpoints):
                    raise ValueError("Provide the two exit contact vertices in the polygon")
            vertices = np.int32(layer.polygon)
            if not _simple_change(vertices, vertices, range(len(vertices))):
                raise ValueError("Draw a simple polygon without touching or crossing itself")
            entries.append((finding, layer))
    return entries


def _combine(inventory, entries, size):
    plan, notes = inventory_plan(inventory)
    for finding, patch in entries:
        if finding.action == "remove":
            plan.exclusions.append(
                Exclusion(polygon=patch.polygon, radius=patch.radius, evidence=patch.evidence)
            )
        else:
            plan.roads.append(patch)
    if len(plan.roads) > 120 or len(plan.exclusions) > 128:
        raise ValueError("Too many patches for the draft inventory")
    return check_plan(plan, notes, size)


def _propose(agent, inventory, tinted, inspection):
    plan, _ = inventory_plan(inventory)
    entries = []
    decisions = []
    for start in range(0, len(inspection.findings), 4):
        group = inspection.findings[start : start + 4]
        lookup = {f.id: f for f in group}
        content = [
            text(
                dict(
                    native_wh=list(agent.source.size),
                    findings=[f.model_dump() for f in group],
                    coordinates="Full scan. Right and bottom of boxes exclusive. Each proposal must stay in its own box.",
                )
            ),
            *agent.index,
        ]
        for f in group:
            for box in _windows(f.box):
                content.extend(_views(agent.source, tinted, box, f.id, 1600))

        def validate(obj, lookup=lookup):
            new = _roads(plan, obj, lookup)
            _combine(inventory, entries + new, agent.source.size)

        result = _request(agent, "propose_repairs", start // 4, content, validate)
        new = _roads(plan, result, lookup)
        entries.extend(new)
        plan.roads.extend(r for _, r in new)
        decisions.extend(result.decisions)
    return entries, decisions


def _footprint(agent, inventory, finding, road, parent, surface):
    layer = _combine(inventory, [(finding, road)], agent.source.size)
    if finding.action == "remove":
        mask = exclusion_mask(agent.source, layer["exclusions"][-1])
        cv2.bitwise_and(mask, parent, dst=mask)
    else:
        layer["roads"] = layer["roads"][-1:]
        mask, _, _ = render(agent.source, layer, agent.check, trace_banks=True)
        if surface:
            mask, _ = inner_surface(agent.source, mask, layer, agent.check)
        mask[parent > 0] = 0
    x, y, u, v = finding.box
    count = cv2.countNonZero(mask)
    if not count:
        return None, "No change to the first draft."
    if count != cv2.countNonZero(mask[y:v, x:u]):
        return None, "Ink fitting moved outside the inspected window."
    if count > parent.size * 0.08:
        return None, "The proposed edit needs a whole-sheet review."
    return mask, None


def _severs(before, after):
    """Reject a cut that breaks a path between surviving ends crossing the review window."""

    def rim(mask):
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        return np.concatenate([labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]])

    old, new = rim(before), rim(after)
    keep = (old != 0) & (new != 0)
    return len(np.unique(np.column_stack([old[keep], new[keep]]), axis=0)) > len(
        np.unique(old[keep])
    )


def _verify(agent, inventory, entries, parent, tinted, surface):
    """The final critic sees the actual delta for every proposal, including overlaps."""
    accepted = []
    decisions = []
    total = np.zeros_like(parent)
    retained = cv2.countNonZero(parent)
    for start in range(0, len(entries), 4):
        layers = {}
        content = [
            text(
                dict(
                    native_wh=list(agent.source.size),
                    key="Blue is unchanged street. Orange marks proposed additions and magenta marks proposed removals.",
                )
            ),
            *agent.index,
        ]
        for finding, road in entries[start : start + 4]:
            agent.check()
            mask, reason = _footprint(agent, inventory, finding, road, parent, surface)
            if reason:
                decisions.append(dict(patch_id=road.id, keep=False, evidence=reason, by="guard"))
                continue
            x, y, u, v = finding.box
            layers[road.id] = (finding, road, mask[y:v, x:u].copy())
            content.append(text(dict(patch_id=road.id, action=finding.action)))
            for box in _windows(finding.box):
                a, b, c, d = box
                local = np.array(tinted.crop(box))
                changed = mask[b:d, a:c] > 0
                color = [255, 102, 0] if finding.action == "add" else [226, 10, 128]
                original = np.asarray(agent.source.crop(box))
                local[changed] = 0.34 * original[changed] + 0.66 * np.array(color)
                for im, view in [
                    (agent.source.crop(box), "source"),
                    (Image.fromarray(local), "proposed"),
                ]:
                    im.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
                    content.extend(
                        pixels(
                            im,
                            dict(id=road.id, view=view, native_box=box, display_wh=list(im.size)),
                        )
                    )
            del mask
        if not layers:
            continue
        result = _request(
            agent,
            "check_repairs",
            start // 4,
            content,
            lambda obj, ids=tuple(layers): exact_ids([p.patch_id for p in obj.decisions], ids),
        )
        by_id = {q.patch_id: q for q in result.decisions}
        for key, (finding, road, delta) in layers.items():
            verdict = by_id[key]
            item = dict(verdict.model_dump(), by="critic", proposed_px=cv2.countNonZero(delta))
            x, y, u, v = finding.box
            local = total[y:v, x:u]
            if verdict.keep and not np.any(delta > local):
                item.update(
                    keep=False, by="guard", evidence="Already covered by another accepted repair."
                )
            if (
                item["keep"]
                and cv2.countNonZero(total) + np.count_nonzero(delta > local) > parent.size * 0.12
            ):
                item.update(
                    keep=False, by="guard", evidence="Aggregate edit needs a whole-sheet review."
                )
            if item["keep"] and finding.action == "remove":
                before = cv2.bitwise_xor(parent[y:v, x:u], local)
                after = cv2.subtract(before, delta)
                n = cv2.countNonZero(before) - cv2.countNonZero(after)
                if n >= retained or _severs(before, after):
                    item.update(
                        keep=False,
                        by="guard",
                        evidence="Cut would empty the draft or sever a through connection.",
                    )
                else:
                    retained -= n
            if item["keep"]:
                np.maximum(local, delta, out=local)
                accepted.append((finding, road))
            decisions.append(item)
    return accepted, decisions, total


def review_draft(agent, inventory, parent, surface):
    """Bounded scan → focused inspection → proposed edits → rendered visual check."""
    agent.check()
    if (
        parent.dtype != np.uint8
        or parent.shape != agent.source.size[::-1]
        or not np.all((parent == 0) | (parent == 255))
    ):
        raise ValueError("Expected an aligned binary 0/255 draft")
    if len(agent.tiles) > 12:
        raise ValueError("Visual self-review supports up to 12 source tiles")
    tinted = overlay(agent.source, parent)
    inspection = _inspect(agent, tinted)
    entries, proposals = _propose(agent, inventory, tinted, inspection)
    accepted, decisions, delta = _verify(agent, inventory, entries, parent, tinted, surface)
    del tinted
    started = time.monotonic()
    final = _combine(inventory, accepted, agent.source.size)
    # The guard intersects cuts with the original mask and additions with its complement.
    # The union can therefore toggle each accepted pixel exactly once.
    mask = cv2.bitwise_xor(parent, delta)
    agent.log("inventory", dict(candidate=1, roads=len(final["roads"]), sha256=fingerprint(final)))
    _, alerts, roads = render(agent.source, final, agent.check, trace_banks=True)
    for f in inspection.findings:
        applied = [r.id for finding, r in accepted if finding.id == f.id]
        change = "addition" if f.action == "add" else "removal"
        msg = f"Check proposed {change}" if applied else f"Check finding. No {change} retained"
        alerts.append(alert("review", msg + ". " + f.evidence, f.box, label=f.id))
    alerts.extend(alert("review", reason, None) for reason in inspection.cautions)
    count = cv2.countNonZero(delta)
    removed = cv2.countNonZero(cv2.bitwise_and(parent, delta))
    qa = dict(
        parent_pixels_sha256=hashlib.sha256(parent.tobytes()).hexdigest(),
        inspection=inspection.model_dump(),
        proposals=[q.model_dump() for q in proposals],
        patches=[dict(id=r.id, finding=f.id, action=f.action) for f, r in entries],
        decisions=decisions,
        added_px=count - removed,
        removed_px=removed,
    )
    agent.log(
        "rendered",
        dict(
            candidate=1,
            street_pixels=cv2.countNonZero(mask),
            seconds=round(time.monotonic() - started, 4),
            added_px=count - removed,
            removed_px=removed,
        ),
    )
    agent.log(
        "verdict",
        dict(
            candidate=1,
            action="revised" if count else "unchanged",
            proposals=len(entries),
            accepted=len(accepted),
            sha256=fingerprint(qa),
        ),
    )
    return final, mask, alerts, roads, qa
