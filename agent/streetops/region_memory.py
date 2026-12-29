"""One visual decision over scan-local IDs. Reuse bounded two-way review."""

from __future__ import annotations

import hashlib
import time
from typing import Annotated, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import ROOT
from .contracts import (
    Exclusion,
    Issue,
    Model,
    Observation,
    Point,
    Ring,
    Road,
    Text,
    check_plan,
    function_tool,
)
from .corridors import MAX_CHOICES, CorridorSurvey, UnverifiedCut, corridors
from .focus import STEP, _draft
from .geometry_memory import Section
from .masks import fingerprint
from .perception import Survey, Unsuitable, survey
from .provider import pixels, text
from .ranked_review import RankedGeometryMemory, _verify_delta
from .render import _simple_change, padded_box, render
from .review_support import _check_paper
from .sketch import check_traversal
from .topology import cut

Region = Annotated[int, Field(ge=1, le=36)]


class Change(Model):
    view: int = Field(ge=0, le=10)
    action: Literal["add", "remove"]
    polygon: Ring
    evidence: Text


class Choice(Model):
    full_survey: bool
    keep: list[Region] = Field(max_length=36)
    unsure: list[Region] = Field(max_length=36)
    changes: list[Change] = Field(max_length=8)
    missing: list[Point] = Field(min_length=1, max_length=3)
    excess: list[Point] = Field(min_length=1, max_length=3)
    evidence: Text


CorridorId = Annotated[int, Field(ge=1, le=MAX_CHOICES)]


class CorridorChoice(Choice):
    keep: list[CorridorId] = Field(max_length=MAX_CHOICES)
    unsure: list[CorridorId] = Field(max_length=MAX_CHOICES)


def _centers(sheet):
    """Find spans excluded by both layers. Group before ranking to avoid repeated views."""
    centers = sheet.pairs.mean(axis=1).astype(int)
    x, y = centers.T
    missed = centers[(sheet.ids[y, x] == 0) & (sheet.core[y, x] == 0)]
    if not len(missed):
        return []
    cells, counts = np.unique(sheet.native(missed) // 512, axis=0, return_counts=True)
    return [
        np.minimum(cells[j] * 512 + 256, np.array(sheet.size) - 1).tolist()
        for j in np.argsort(-counts, kind="stable")
        if counts[j] >= 3
    ]


def _corridor_windows(sheet, regions):
    """Cover dispersed choices before spending more views on one large option."""
    w, h = sheet.size
    side = min(2368, w, h)
    boxes = [(0, 0, w, h)]
    points = [r["at"] for r in regions] + _centers(sheet)[:2]
    # Include secondary probes at the ends of long arms.
    ends = []
    for r in regions:
        a, b, u, v = r["box"]
        if max(u - a, v - b) > side * 0.7:
            ends.extend([[a, b], [u - 1, v - 1]])
    if not points:
        return boxes
    xy = np.int32(points + ends)
    weight = np.array([1.0] * len(points) + [0.15] * len(ends))

    # Enumerate candidate translations of a fixed crop, including flush
    # edges. Interior badges need context on every side.
    def coverage(coords, extent):
        positions = np.unique(
            np.clip(
                np.concatenate([coords - side * f for f in (0.12, 0.50, 0.88)]).round(),
                0,
                extent - side,
            )
        ).astype(int)
        offset = coords[None, :] - positions[:, None]
        lo = np.where(positions[:, None] == 0, side, offset)
        hi = np.where(positions[:, None] == extent - side, side, side - offset)
        margin = np.minimum(lo, hi)
        return positions, np.where(margin >= side * 0.10, 1 + 0.05 * margin / side, 0)

    left, horiz = coverage(xy[:, 0], w)
    top, vert = coverage(xy[:, 1], h)
    for _ in range(10):
        score = (horiz * weight) @ vert.T
        if not score.max():
            break
        i, j = np.unravel_index(score.argmax(), score.shape)
        a, b = int(left[i]), int(top[j])
        boxes.append((a, b, a + side, b + side))
        weight[(horiz[i] * vert[j]) > 0] = 0
    return boxes


def windows(sheet: Survey, regions):
    if isinstance(sheet, CorridorSurvey):
        return _corridor_windows(sheet, regions)
    w, h = sheet.size
    side = min(2240, w, h)
    boxes = [(0, 0, w, h)]
    seeds = _centers(sheet)[:2]
    # Interleave missed spans and large decisions. One panel covers nearby IDs.
    points = [r["at"] for r in regions]
    points[2:2] = seeds
    for x, y in points:
        if len(boxes) >= 11:
            break
        if any(
            a - 1 <= x < c
            and b - 1 <= y < d
            and min(
                x - a if a else side,
                c - x if c < w else side,
                y - b if b else side,
                d - y if d < h else side,
            )
            > side * 0.14
            for a, b, c, d in boxes[1:]
        ):
            continue
        left = max(0, min(w - side, x - side // 2))
        top = max(0, min(h - side, y - side // 2))
        box = (left, top, left + side, top + side)
        if box not in boxes:
            boxes.append(box)
    return boxes


def _project(point, box):
    if any(not 0 <= v <= 1000 for v in point):
        raise ValueError("Outside normalized coordinates")
    return [
        a + round(v * (b - a - 1) / 1000) for v, a, b in zip(point, box[:2], box[2:], strict=True)
    ]


def _views(agent, sheet, regions, boxes):
    yield text(dict(candidate_ids=[i["id"] for i in regions], max_view=len(boxes) - 1))
    w, h = sheet.size
    for j, (a, b, c, d) in enumerate(boxes):
        agent.check()
        image = agent.source.crop((a, b, c, d))
        size = 2048 if not j else 1008
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        u, v = image.size
        labels = [
            (i["id"], round((x - a) * u / (c - a)), round((y - b) * v / (d - b)))
            for i in regions
            for x, y in [i["at"]]
            if a <= x < c and b <= y < d
        ]
        meta = dict(view=j, display_wh=[u, v], centers=[k for k, x, y in labels])
        yield from pixels(image, dict(meta, layer="original"))

        def layer(mask, a=a, b=b, c=c, d=d, u=u, v=v):
            rows, cols = mask.shape
            clip = mask[
                round(b * rows / h) : round(d * rows / h), round(a * cols / w) : round(c * cols / w)
            ]
            return cv2.resize(clip, (u, v), interpolation=cv2.INTER_NEAREST)

        ids = layer(sheet.ids)
        image.paste((0, 132, 240), mask=Image.fromarray(99 * layer(sheet.core)))
        image.paste((255, 132, 0), mask=Image.fromarray(120 * np.uint8(ids > 0)))
        marked = np.asarray(image).copy()
        for k in np.unique(ids):
            if k:
                paths, _ = cv2.findContours(
                    np.uint8(ids == k), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(marked, paths, -1, (203, 64, 0), 2)
        for i, x, y in labels:
            r = 19 if j else 22
            x, y = max(r, min(u - r, x)), max(r, min(v - r, y))
            cv2.circle(marked, (x, y), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(marked, (x, y), r - 2, (150, 40, 0), -1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(str(i), cv2.FONT_HERSHEY_DUPLEX, 0.76, 2)
            cv2.putText(
                marked,
                str(i),
                (x - tw // 2, y + th // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                0.76,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        yield from pixels(Image.fromarray(marked), dict(meta, layer="blue core and orange options"))


def _change(sheet, mask, boxes, patch):
    if patch.view >= len(boxes):
        raise ValueError("Missing view")
    points = [_project(p, boxes[patch.view]) for p in patch.polygon]
    if points[-1] == points[0]:
        points.pop()
    if isinstance(sheet, CorridorSurvey):
        return sheet.change(mask, sheet.project(points), patch.action)
    shape = np.array(sheet.ids.shape[::-1])
    polygon = np.int32(np.minimum(np.rint(np.array(points) * shape / sheet.size), shape - 1))
    if len(polygon) < 3 or not _simple_change(polygon, polygon, range(len(polygon))):
        raise ValueError("Non-simple correction")
    area = cv2.fillPoly(np.zeros_like(mask), [polygon], 1)
    add = patch.action == "add"
    delta = area & (1 - mask if add else mask)
    n = int(delta.sum())
    if not 0 < n <= 0.035 * mask.size:
        raise ValueError("Empty or oversized change")
    if add:
        # A freehand overlap cannot authorize a jump across walls. Only grow on
        # reachable open paper, with no access to a painted building interior.
        labels = cv2.connectedComponents(area & (sheet.paper | mask), connectivity=4)[1]
        connected = np.zeros(int(labels.max()) + 1, bool)
        connected[labels[(mask & area) != 0]] = True
        connected[0] = False
        change = np.uint8(connected[labels]) & delta
        if change.sum() < n * 0.55:
            raise ValueError("Disconnected or enclosed addition")
        return mask | change
    after = mask & (1 - area)
    if np.any(delta & sheet.core) and cut(mask, after, coarse=True):
        raise ValueError("Cuts stable street topology")
    return after


def resolve(sheet, regions, boxes, result):
    flexible = isinstance(sheet, CorridorSurvey)
    choice = (CorridorChoice if flexible else Choice).model_validate(result)
    if choice.full_survey:
        raise Unsuitable("Complete read requested")
    requested = choice.keep + choice.unsure
    if len(set(requested)) != len(requested) or not set(requested) <= {r["id"] for r in regions}:
        raise Unsuitable("Inconsistent region IDs")
    if sum(r["area"] for r in regions if r["id"] in choice.unsure) > 0.025 * sheet.ids.size:
        raise Unsuitable("Unresolved area too large")
    mask = sheet.mask(choice.keep)
    issues = []
    for i in choice.unsure:
        issues.append(
            Issue(
                id=f"region-{i}",
                box=regions[i - 1]["box"],
                evidence="Reopen disputed street candidate",
            )
        )
    outcomes = []
    blocked = {"add": [], "remove": []}
    if flexible:
        sheet.refused.clear()
    for i, patch in enumerate(choice.changes):
        previous = len(sheet.cleanups) if flexible else 0
        try:
            mask = _change(sheet, mask, boxes, patch)
        except ValueError as exc:
            if patch.view >= len(boxes):
                raise Unsuitable("Invalid local view") from exc
            box = list(boxes[patch.view])
            if flexible:
                # Retain the failed edit, not the centre of an unrelated large view.
                outline = [_project(pt, box) for pt in patch.polygon]
                if (
                    sheet.confirm_cuts
                    and isinstance(exc, UnverifiedCut)
                    and patch.action == "remove"
                ):
                    if outline[-1] == outline[0]:
                        outline.pop()
                    sheet.refused.append((sheet.project(outline), tuple(box)))
                box = padded_box(outline, sheet.size, 48)
                blocked[patch.action].append(
                    [(a + b) // 2 for a, b in zip(box[:2], box[2:], strict=True)]
                )
            issues.append(Issue(id=f"patch-{i}", box=box, evidence=patch.evidence))
            outcomes.append(str(exc))
        else:
            if flexible and len(sheet.cleanups) > previous:
                sheet.cleanups[-1]["slot"] = i + 1
            outcomes.append("applied")
    x, y = sheet.pairs.mean(axis=1).astype(int).T
    if mask[y, x].mean() < 0.48 or mask.mean() < 0.04:
        raise Unsuitable("Insufficient bank agreement")
    plan = sheet.plan(mask)
    if flexible:
        sheet.committed = mask
    plan.unresolved.extend(issues)
    points = {
        action: [_project(p, boxes[0]) for p in pts]
        for action, pts in (("add", choice.missing), ("remove", choice.excess))
    }
    for action, failed in blocked.items():
        points[action][:0] = failed
    return plan, choice, points, outcomes


def _observations(agent, sheet, plan, choice):
    # Attribute coverage to the local scan, not to imaginary model tile calls.
    notes = []
    w, h = sheet.size
    rows, cols = sheet.core.shape
    for tile in agent.tiles:
        x, y, u, v = tile["box"]
        sl = np.s_[
            round(y * rows / h) : round(v * rows / h), round(x * cols / w) : round(u * cols / w)
        ]
        ids = np.unique(sheet.ids[sl])
        roads = [
            r.id
            for r in plan.roads
            if _intersects(tile["box"], padded_box(r.polygon, sheet.size, 0))
        ]
        notes.append(
            Observation(
                tile_id=tile["id"],
                roads=roads,
                observation=f"Local scan. Core {sheet.core[sl].mean():.3f}. Region IDs {ids[ids > 0].tolist()}.",
                nonroad=f"Tint coverage {sheet.paint[sl].mean():.3f}. Sheet decision: {choice.evidence}"[
                    :2200
                ],
                edge="Printed walls and finite paper extent, subject to visual review.",
            )
        )
    return notes


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def geometry_hashes(sheet):
    planes = (sheet.core, sheet.ids, sheet.pairs)
    if isinstance(sheet, CorridorSurvey):
        planes += (sheet.paper, sheet.paint, sheet.walls)
    return [hashlib.sha256(memoryview(a)).hexdigest() for a in planes]


class RegionMemory(RankedGeometryMemory):
    choice = Choice
    instructions = ("evidence", "regions")

    def scan(self, agent):
        return survey(agent.source, agent.check)

    def risks(self, agent, plan, mask, *, reserve=None):
        risks, paint = super().risks(agent, plan, mask, reserve=reserve)
        for action, points in self.probes.items():
            for i, p in enumerate(points):
                risks.append(((2, 300000 // (1 + i)), action, p, "visual_probe"))
        return risks, paint

    def _draft(self, agent):
        start = time.monotonic()
        sheet = self.scan(agent)
        regions = list(sheet.regions())
        boxes = windows(sheet, regions)
        receipt = dict(
            seconds=round(time.monotonic() - start, 3),
            grid=list(sheet.ids.shape),
            support=round(sheet.support, 5),
            regions=regions,
            windows=boxes,
            spans=len(sheet.pairs),
            core=int(sheet.core.sum()),
            options=int(cv2.countNonZero(sheet.ids)),
            geometry=geometry_hashes(sheet),
        )
        if isinstance(sheet, CorridorSurvey) and sheet.local_edits:
            receipt["local_edits"] = True
            if sheet.barriers:
                receipt["barriers"] = True
                if sheet.confirm_cuts:
                    receipt["confirm_cuts"] = True
        agent.log("perception", receipt)
        tool = "resolve_regions"
        guide = "\n\n".join(
            (ROOT / "policy" / (p + ".txt")).read_text().strip() for p in self.instructions
        )
        spec = function_tool(
            tool,
            self.choice,
            "Select whole regions. Correct only residual local errors. Flag risks in both directions.",
        )
        answer = agent.gateway.call(
            "perception.0", guide, list(_views(agent, sheet, regions, boxes)), [spec], 6144
        )
        if answer.get("name") != tool:
            raise Unsuitable("Invalid selection tool")
        try:
            plan, choice, self.probes, outcomes = resolve(
                sheet, regions, boxes, answer.get("arguments")
            )
            notes = _observations(agent, sheet, plan, choice)
            check_plan(plan, notes, sheet.size)
        except Unsuitable:
            raise
        except ValueError as exc:
            raise Unsuitable("Unsafe region decision") from exc
        agent.log(
            "tool_valid",
            dict(step="perception.0", tool=tool, input_sha256=fingerprint(answer["arguments"])),
        )
        agent.log(
            "regions_resolved",
            dict(
                keep=choice.keep,
                unsure=choice.unsure,
                patches=outcomes,
                probes=self.probes,
                plan_sha256=fingerprint(plan.model_dump()),
            ),
        )
        if isinstance(sheet, CorridorSurvey) and sheet.cleanups:
            agent.log("region_cleanup", dict(edits=sheet.cleanups.copy()))
        agent.notes.extend(notes)
        agent.log(
            "observed",
            dict(
                ids=[t.tile_id for t in notes],
                source="local_pixels",
                recorded=len(notes),
                total=len(notes),
                receipt=fingerprint(receipt["geometry"]),
            ),
        )
        # Store supported spans only as integrity constraints. Missing pairs
        # outside the offer remain independent search seeds, not hard labels.
        x, y = sheet.pairs.mean(axis=1).astype(int).T
        supported = sheet.core[y, x] != 0
        if isinstance(sheet, CorridorSurvey):
            supported &= sheet.committed[y, x] != 0
        for pair in sheet.native(sheet.pairs[supported]).tolist():
            self.sections.append((Section(road_id="core", a=pair[0], b=pair[1]), 2))
        self.probes["add"].extend(_centers(sheet)[:2])
        distance = cv2.distanceTransform(sheet.paint, cv2.DIST_L2, 5)
        for y in range(0, len(distance), 256):
            for x in range(0, distance.shape[1], 256):
                _, d, _, (u, v) = cv2.minMaxLoc(distance[y : y + 256, x : x + 256])
                if d >= 18:
                    self.protected.add(tuple(sheet.native((x + u, y + v)).tolist()))
        return plan

    def trace(self, agent):
        agent.log("stage", dict(route="compact", engine="regions"), "observe")
        try:
            plan = self._draft(agent)
        except Unsuitable as exc:
            agent.log("perception_fallback", dict(reason=str(exc)))
            agent.geometry = RankedGeometryMemory()
            return agent.geometry.trace(agent)

        def validate(proposal):
            check_traversal(proposal)
            check_plan(proposal, agent.notes, agent.source.size)

        return self.finish(agent, plan, validate)


class CorridorMemory(RegionMemory):
    """Resolve choices once and reuse the same editable surface for the visual audit."""

    choice = CorridorChoice
    instructions = ("evidence", "regions", "corridors")

    def scan(self, agent):
        self.surface = corridors(agent.source, agent.check)
        mode = getattr(agent, "memory", None)
        self.surface.confirm_cuts = mode == "confirmed_corridors"
        self.surface.barriers = self.surface.confirm_cuts or mode == "barrier_corridors"
        self.surface.local_edits = self.surface.barriers or mode == "local_corridors"
        self.preview = None
        return self.surface

    def risks(self, agent, plan, mask, *, reserve=None):
        risks, paint = super().risks(agent, plan, mask, reserve=reserve)
        # A declined region with repeated opposing frontages deserves a
        # fresh inspection. No geometry is added from these votes alone.
        sheet = self.surface
        if sheet.barriers and (bank := sheet.internal_bank(mask)):
            area, point = bank
            risks.append(((2, area), "remove", point, "internal_bank"))
        pairs = sheet.pairs[sheet.fronted()]
        centers = pairs.mean(axis=1).astype(int)
        native = sheet.native(centers)
        missing = mask[native[:, 1], native[:, 0]] == 0
        ids = sheet.ids[centers[:, 1], centers[:, 0]]
        for i in np.unique(ids[missing]):
            group = (ids == i) & missing
            if i and group.sum() >= 3:
                points = native[group]
                at = points[np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1))]
                widths = np.linalg.norm(np.diff(sheet.native(pairs[group]), axis=1), axis=2)
                area = int(widths.sum() * min(sheet.size) * 0.012)
                risks.append(((2, area), "add", at.tolist(), "declined_frontage"))
        return risks, paint

    def trace(self, agent):
        try:
            return super().trace(agent)
        finally:
            self.surface = self.preview = None

    def checked_patch(self, agent, plan, draft, paint, located, edit, validate, mask, gray, info):
        sheet = self.surface
        polygon = sheet.project(edit.polygon)
        start = len(sheet.cleanups)
        pocket = None
        try:
            candidate = sheet.change(sheet.committed, polygon, located["action"])
        except UnverifiedCut:
            # Require a refusal in the initial turn, a separate review view
            # and a source-derived bank nomination. Never relax a split veto.
            if (
                not sheet.confirm_cuts
                or located["action"] != "remove"
                or located.get("check") != "internal_bank"
            ):
                raise
            agreement = sheet.agreement(polygon, located["box"])
            if agreement < 0.8:
                raise
            pocket = []
            info["confirmation"] = dict(overlap=round(agreement, 4), checks=pocket)
            candidate = sheet.change(sheet.committed, polygon, "remove", pocket=pocket)
        if len(sheet.cleanups) > start:
            info["cleanup"] = sheet.cleanups.pop()
        if sheet.local_edits and located["action"] == "remove":
            # A subtraction is representable as a single cut. Re-simplifying
            # the surrounding network can move vertices outside the window.
            # The grid check above and the native checks below both still apply.
            revised = plan.model_copy(deep=True)
            revised.exclusions.append(
                Exclusion(polygon=edit.polygon, radius=0, evidence=edit.evidence)
            )
            info["local_cut"] = True
        else:
            # Never draw through a prior exclusion by appending a polygon.
            # Those cases require rebuilding the enclosing ring as in A42.
            overlay = sheet.overlay(candidate) if sheet.local_edits else None
            if overlay and not _hits_cut(overlay, plan, draft.shape):
                revised = plan.model_copy(deep=True)
                revised.roads.append(
                    Road(
                        id=f"local-{len(plan.roads)}",
                        name=edit.name,
                        polygon=overlay,
                        radius=min(14, max(3, round(min(sheet.size) * 0.002))),
                        evidence=edit.evidence,
                        continuation="Extend the adjacent street",
                        exits=[],
                        obstacles=[],
                        fixed_edges=[],
                    )
                )
                info["local_add"] = True
            else:
                revised = sheet.plan(candidate)
                revised.unresolved = list(plan.unresolved)
        validate(revised)
        updated = _draft(revised, draft.shape)
        before = mask if self.preview is None else self.preview
        _verify_delta(located, draft, updated, before[::STEP, ::STEP], paint)
        inventory = check_plan(revised, agent.notes, sheet.size)
        after = render(agent.source, inventory, agent.check, trace_banks=True)[0]
        info["support"] = []
        _check_rendered(
            sheet,
            edit,
            located,
            before,
            after,
            gray,
            self.protected,
            info["support"],
            pocket=pocket,
        )
        # Commit only when both the vector plan and the rendered pixels agree.
        sheet.committed, self.preview = candidate, after
        return revised, updated


def _hits_cut(polygon, plan, shape):
    if not plan.exclusions:
        return False
    occupied = np.zeros(shape, np.uint8)
    for item in plan.exclusions:
        cv2.fillPoly(occupied, [np.int32(item.polygon) // STEP], 1)
    patch = cv2.fillPoly(np.zeros_like(occupied), [np.int32(polygon) // STEP], 1)
    return bool((occupied & patch).any())


def _check_rendered(sheet, edit, located, before, after, gray, protected, evidence, *, pocket=None):
    a, b, c, d = located["box"]
    change = before ^ after
    x, y, w, h = cv2.boundingRect(change)
    if not w or not (a <= x and b <= y and x + w <= c and y + h <= d):
        raise ValueError("Rendered correction escapes the review view or is empty")
    sl = np.s_[b:d, a:c]
    old = np.uint8(before[sl] != 0)
    new = np.uint8(after[sl] != 0)
    delta = old ^ new
    add = located["action"] == "add"
    intended = delta & (new if add else old)
    radius = min(14, max(3, round(min(sheet.size) * 0.002)))
    u, v = np.int32(located["at"]) - [a, b]
    if not intended[max(0, v - radius) : v + radius + 1, max(0, u - radius) : u + radius + 1].any():
        raise ValueError("Correction no longer reaches the selected point")
    region = cv2.fillPoly(np.zeros_like(old), [np.int32(edit.polygon) - np.int32([a, b])], 1)
    if (
        cv2.countNonZero(intended) < max(60 * STEP**2, cv2.countNonZero(delta) * 0.95)
        or cv2.distanceTransform(1 - region, cv2.DIST_L2, 5)[delta != 0].max() > 2 * radius
    ):
        raise ValueError("Rendered correction changes unrelated geometry")
    if add:
        if any(a <= u < c and b <= v < d and intended[v - b, u - a] for u, v in protected):
            raise ValueError("Correction covers protected interior")
        local = gray()[sl]
        ink = np.uint8(local < min(165, float(np.percentile(local, 80)) - 40))
        _check_paper(old, intended, ink, radius, evidence, corridor=True)
    else:
        if sheet.local_edits:
            sheet.check_rendered_cut(before, after, (x, y, w, h), pocket=pocket)
        centers = sheet.pairs[sheet.fronted()].mean(axis=1).astype(int)
        for u, v in sheet.native(centers[sheet.core[centers[:, 1], centers[:, 0]] != 0]):
            if a <= u < c and b <= v < d and intended[v - b, u - a]:
                raise ValueError("Correction removes a supported street midpoint")
