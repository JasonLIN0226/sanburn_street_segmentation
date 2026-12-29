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
from .contracts import Issue, Model, Observation, Point, Ring, Text, check_plan, function_tool
from .geometry_memory import Section
from .masks import fingerprint
from .perception import Survey, Unsuitable, survey
from .provider import pixels, text
from .ranked_review import RankedGeometryMemory
from .render import _simple_change, padded_box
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


def windows(sheet: Survey, regions):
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
    choice = Choice.model_validate(result)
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
    for i, patch in enumerate(choice.changes):
        try:
            mask = _change(sheet, mask, boxes, patch)
        except ValueError as exc:
            if patch.view >= len(boxes):
                raise Unsuitable("Invalid local view") from exc
            issues.append(
                Issue(id=f"patch-{i}", box=list(boxes[patch.view]), evidence=patch.evidence)
            )
            outcomes.append(str(exc))
        else:
            outcomes.append("applied")
    x, y = sheet.pairs.mean(axis=1).astype(int).T
    if mask[y, x].mean() < 0.48 or mask.mean() < 0.04:
        raise Unsuitable("Insufficient bank agreement")
    plan = sheet.plan(mask)
    plan.unresolved.extend(issues)
    points = {
        action: [_project(p, boxes[0]) for p in pts]
        for action, pts in (("add", choice.missing), ("remove", choice.excess))
    }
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


class RegionMemory(RankedGeometryMemory):
    def risks(self, agent, plan, mask, *, reserve=None):
        risks, paint = super().risks(agent, plan, mask, reserve=reserve)
        for action, points in self.probes.items():
            for i, p in enumerate(points):
                risks.append(((2, 300000 // (1 + i)), action, p, "visual_probe"))
        return risks, paint

    def _draft(self, agent):
        start = time.monotonic()
        sheet = survey(agent.source, agent.check)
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
            geometry=[
                hashlib.sha256(memoryview(a)).hexdigest()
                for a in (sheet.core, sheet.ids, sheet.pairs)
            ],
        )
        agent.log("perception", receipt)
        tool = "resolve_regions"
        guide = "\n\n".join(
            (ROOT / "policy" / (p + ".txt")).read_text().strip() for p in ("evidence", "regions")
        )
        spec = function_tool(
            tool,
            Choice,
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
        for pair in sheet.native(sheet.pairs[sheet.core[y, x] != 0]).tolist():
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
