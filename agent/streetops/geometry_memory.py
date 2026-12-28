"""One sheet's native observations, linked planning turns and two-sided visual audit."""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import BANK_MODES, ROOT, TAGGED_MODES
from .contracts import (
    Box,
    Details,
    Id,
    Model,
    Observation,
    Point,
    RetryTiles,
    Ring,
    Text,
    check_plan,
    exact_ids,
    function_tool,
    native_details,
    prior_detail,
    trim_windows,
    validate_box,
)
from .detail_memory import fresh_strip
from .focus import STEP, _apply, _draft, _intrusions, _paint, _unexplained
from .masks import fingerprint
from .provider import OPTIONAL_FAILURES, UnusableToolOutput, pixels, skipped, text
from .render import alert, padded_box, render
from .sketch import check_traversal


class Section(Model):
    road_id: Id
    a: Point
    b: Point


class Tile(Model):
    tile_id: Id
    roads: list[Id] = Field(max_length=40)
    sections: list[Section] = Field(max_length=24)
    protected: list[Point] = Field(max_length=16)
    observation: Text
    nonroad: Text
    edge: Text


class SectionBatch(Model):
    observations: list[Tile] = Field(min_length=1, max_length=4)

    def validate_tiles(self, windows):
        index = {w["id"]: w["box"] for w in windows}
        exact_ids((t.tile_id for t in self.observations), index)
        for t in self.observations:
            left, top, right, bottom = index[t.tile_id]
            points = list(t.protected)
            for s in t.sections:
                if s.road_id not in t.roads or s.a == s.b:
                    raise ValueError(f"{t.tile_id} needs distinct banks and a road ID in roads")
                points.extend((s.a, s.b))
            if any(not (left <= x < right and top <= y < bottom) for x, y in points):
                raise ValueError(
                    f"Use native points inside {t.tile_id} {index[t.tile_id]} or omit the measurement"
                )


_NATIVE_POINT = re.compile(r"(\[|\()\s*(-?[0-9]{1,7})\s*,\s*(-?[0-9]{1,7})\s*(\]|\))")


def _anchor_warning(image, notes):
    """Flag unsupported coordinates volunteered in prose, before planning.

    This is a one-sided test. Dark type, symbols and interior features may
    also have ink. An unflagged point is never a verified bank or an exit.
    """
    seen, weak = set(), []
    w, h = image.size
    for tile in notes:
        for line in (tile.observation, tile.edge):
            for left, sx, sy, right in _NATIVE_POINT.findall(line):
                if (left, right) not in (("[", "]"), ("(", ")")):
                    continue
                x, y = int(sx), int(sy)
                if (x, y) in seen:
                    continue
                seen.add((x, y))
                if 0 <= x < w and 0 <= y < h:
                    # Use the same contrast criterion as the section check.
                    # Search up to the ordinary 12 px printed-bank snap radius.
                    box = (max(0, x - 12), max(0, y - 12), min(w, x + 13), min(h, y + 13))
                    a = np.asarray(image.crop(box).convert("L"))
                    if np.count_nonzero(a < min(165, float(np.percentile(a, 80)) - 40)) >= 9:
                        continue
                weak.append([x, y])
    if not weak:
        return {}
    return dict(
        unverified_native_points=weak[:16],
        unverified_count=len(weak),
        check="These observations lack nearby ink or are outside the scan. Relocate both banks and their direction on the source before drawing. Nearby ink alone can be a symbol. Use an existing detail round if needed.",
    )


def shared_windows(group):
    """Remove only duplicate right/bottom strips visible in this same read.

    Preserve native origins, group order and the 2304:1600 mapping. Removing
    288 native pixels removes 200 display pixels (25 complete JPEG blocks).
    An adjacent original covers the strip. If it is shortened in turn, the
    covering window is always farther right or down within the same group.
    """

    def cut(overlap):
        # Keep the usual seam allowance, and at least half of each window.
        return 288 * min(4, max(0, (overlap - 192) // 288))

    result = []
    for tile in group:
        left, top, right, bottom = tile["box"]
        dx = dy = 0
        if right - left == bottom - top == 2304:
            for other in group:
                x, y, u, v = other["box"]
                if (y, v) == (top, bottom) and left < x < right < u:
                    dx = max(dx, cut(right - x))
                if (x, u) == (left, right) and top < y < bottom < v:
                    dy = max(dy, cut(bottom - y))
        result.append(dict(tile, box=[left, top, right - dx, bottom - dy]))
    return result


def _survey_image(source, original, tile):
    """Resize once with the original sampling lattice, then clip JPEG blocks."""
    view = source.crop(original["box"])
    view.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    if tile["box"] != original["box"]:
        x, y, r, b = tile["box"]
        view = view.crop((0, 0, (r - x) * 25 // 36, (b - y) * 25 // 36))
    return view


def _tile_check(windows, *, partial, log):
    """Hold valid records for this group only. Always validate the full merge."""
    saved = {}
    by_id = {w["id"]: w for w in windows}

    def validate(batch):
        if saved:
            corrections = {t.tile_id: t for t in batch.observations}
            exact_ids((t.tile_id for t in batch.observations), by_id.keys() - saved.keys())
            combined = saved | corrections
            batch = SectionBatch(observations=[combined[k] for k in by_id])
            batch.validate_tiles(windows)
            log(
                "tile_correction",
                dict(
                    retained=len(saved),
                    replaced=len(corrections),
                    merged_sha256=fingerprint(batch.model_dump()),
                ),
            )
        else:
            try:
                batch.validate_tiles(windows)
            except ValueError as error:
                if not partial:
                    raise
                # Missing / duplicate IDs are ambiguous. Request the whole
                # batch in that case, just like a schema failure.
                exact_ids((t.tile_id for t in batch.observations), by_id)
                for tile in batch.observations:
                    try:
                        SectionBatch(observations=[tile]).validate_tiles([by_id[tile.tile_id]])
                    except ValueError:
                        continue
                    saved[tile.tile_id] = tile
                if not saved:
                    raise
                invalid = sorted(by_id.keys() - saved.keys())
                raise RetryTiles(f"Invalid tile IDs {invalid}. {error}") from error
        return batch

    return validate


class Reopen(Model):
    missing: Point | None
    excess: Point | None


class Edit(Model):
    target: int = Field(ge=1, le=6)
    name: Id
    evidence: Text
    polygon: Ring

    def expand(self, index):
        from .sketch import Course

        return Course(**self.model_dump(exclude={"target"})).expand(index)


class Audit(Model):
    missing: Text
    excess: Text
    add: list[Edit] = Field(max_length=3)
    remove: list[Edit] = Field(max_length=3)
    unresolved: list[Box] = Field(max_length=6)

    def validate_targets(self, targets, size):
        for box in self.unresolved:
            validate_box(box, size)
        used = set()
        for action in ("add", "remove"):
            for e in getattr(self, action):
                if (
                    e.target in used
                    or e.target > len(targets)
                    or targets[e.target - 1]["action"] != action
                ):
                    raise ValueError("Unknown, duplicate or reversed target")
                used.add(e.target)


def _ink(image, end, other):
    """A short nearby parallel stroke is a cue. Never move a bank to a dark pixel here."""
    normal = np.subtract(other, end)
    width = np.linalg.norm(normal)
    normal = normal / width
    tangent = np.array([-normal[1], normal[0]])
    radius = int(np.clip(width * 0.10, 6, 28))
    # Sample several positions along the putative wall. A solitary dark
    # character, a solid fill or a single coincident pixel is insufficient.
    grid = (
        np.array(end)
        + normal * np.arange(-radius, radius + 1)[:, None, None]
        + tangent * np.arange(-14, 15, 2)[None, :, None]
    )
    x0, y0, x1, y1 = padded_box([end], image.size, radius + 16)
    tile = np.asarray(image.crop((x0, y0, x1, y1)).convert("L"))
    xy = np.rint(grid).astype(int) - [x0, y0]
    good = ((xy >= 0) & (xy < [x1 - x0, y1 - y0])).all(axis=2)
    samples = np.full(good.shape, 255, np.uint8)
    samples[good] = tile[xy[good, 1], xy[good, 0]]
    dark = samples < min(165, float(np.percentile(samples[good], 80)) - 40)
    counts = cv2.dilate(np.uint8(dark), np.ones((5, 1), np.uint8)).sum(axis=1)
    return int(counts.max() >= 9)


def _paired_view(image, mask, box, label, limit):
    source = image.crop(box)
    source.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    x, y, u, v = box
    layer = Image.fromarray(mask[y:v, x:u]).resize(source.size, Image.Resampling.BOX)
    blue = source.copy()
    blue.paste((12, 104, 255), mask=layer.point(lambda value: value * 0.46))
    for name, view in (("scan", source), ("first mask", blue)):
        yield from pixels(view, dict(target=label, box=box, view=name, display_wh=list(view.size)))


@dataclass
class GeometryMemory:
    # These objects live for a single initial job. Only validated source tool
    # receipts are used to reconstruct them after an interrupted attempt.
    sections: list = field(default_factory=list)
    protected: set = field(default_factory=set)

    def remember(self, image, batch):
        support = {}
        for t in batch.observations:
            self.protected.update(map(tuple, t.protected))
            scores = []
            for s in t.sections:
                count = _ink(image, s.a, s.b) + _ink(image, s.b, s.a)
                self.sections.append((s, count))
                scores.append(count)
            support[t.tile_id] = scores
        return support

    def collect(self, agent):
        windows = trim_windows(agent.tiles) if agent.trim_overlap else agent.tiles
        groups = [windows[i : i + 4] for i in range(0, len(windows), 4)]
        content, receipt = list(agent.index), {}
        for i, originals in enumerate(groups):
            group = shared_windows(originals) if agent.memory == "efficient_geometry" else originals
            if group != originals:
                agent.log(
                    "shared_windows",
                    dict(batch=i + 1, windows=[dict(id=t["id"], box=t["box"]) for t in group]),
                )
            ids = [t["id"] for t in group]
            agent.log("stage", dict(batch=i + 1, total=len(groups), route="compact"), "observe")
            content.append(
                text(
                    dict(
                        receipt,
                        phase="read",
                        batch=i + 1,
                        total=len(groups),
                        required_ids=ids,
                        native_wh=list(agent.source.size),
                    )
                )
            )
            for original, tile in zip(originals, group, strict=True):
                agent.check()
                view = _survey_image(agent.source, original, tile)
                content.extend(pixels(view, dict(tile, display_wh=list(view.size))))
            if not i:
                content.append(
                    dict(
                        text("First source group complete."),
                        prompt_cache_breakpoint={"mode": "explicit"},
                    )
                )
            batch = agent.call(
                f"sheet.{i}",
                "sections",
                content,
                ["record_source_batch"],
                6144,
                _tile_check(group, partial=agent.memory in TAGGED_MODES, log=agent.log),
            )
            support = self.remember(agent.source, batch)
            agent.notes.extend(
                Observation(**t.model_dump(exclude={"sections", "protected"}))
                for t in batch.observations
            )
            # The socket has the original tool output. A stateless fallback
            # receives the identical baseline evidence plus each validated note.
            receipt = dict(
                batch_receipt=i + 1,
                saved_observations=batch.model_dump()["observations"],
                ink_support_by_section=support,
            )
            agent.log(
                "observed",
                dict(
                    ids=ids,
                    recorded=len(agent.notes),
                    total=len(windows),
                    image_batch_sha256=fingerprint(content),
                    bank_support=support,
                ),
            )
        exact_ids((n.tile_id for n in agent.notes), (t["id"] for t in agent.tiles))
        if agent.memory in TAGGED_MODES:
            warning = _anchor_warning(agent.source, agent.notes)
            if warning:
                receipt.update(warning)
                agent.log("anchor_warning", dict(count=warning["unverified_count"]))
        if agent.memory in BANK_MODES:
            from .bank_pairs import bank_evidence, plan_advice

            start = time.monotonic()
            evidence = bank_evidence(agent.source, self.sections, agent.check)
            receipt.update(plan_advice(evidence))
            agent.log("bank_evidence", dict(evidence, seconds=time.monotonic() - start))
        rounds = min(3, len(groups))
        content.append(
            text(
                dict(
                    receipt,
                    phase="plan",
                    detail_rounds_remaining=rounds,
                    known_road_ids=sorted({k for t in agent.notes for k in t.roads}),
                )
            )
        )
        agent.log(
            "sheet_memory",
            dict(
                mode=agent.memory,
                sections=len(self.sections),
                paired_ink=sum(n == 2 for _, n in self.sections),
                protected=len(self.protected),
                sha256=fingerprint(content),
            ),
        )
        agent.log("stage", dict(route="compact", candidate=1), "plan")
        return content, len(groups), rounds

    def trace(self, agent):
        size = agent.source.size
        content, offset, rounds = self.collect(agent)

        def validate(value):
            if isinstance(value, Details):
                if agent.memory in TAGGED_MODES:
                    value = native_details(value, size)
                seen = set() if agent.memory in BANK_MODES else agent.requested.copy()
                for r in value.regions:
                    validate_box(r.box, size, crop=True)
                    if tuple(r.box) in seen:
                        raise ValueError("Duplicate detail request. Use the existing crop.")
                    seen.add(tuple(r.box))
                return value
            else:
                check_traversal(value)
                check_plan(value, agent.notes, size)

        for i in range(rounds + 1):
            tools = ["submit_roads"] + (["view_source_details"] if i < rounds else [])
            plan = agent.call(f"sheet.{offset + i}", "sections", content, tools, 18432, validate)
            if not isinstance(plan, Details):
                break
            remaining = rounds - i - 1
            agent.log(
                "details",
                dict(round=i + 1, remaining=remaining, regions=[r.box for r in plan.regions]),
            )
            reused = {}
            earlier = agent.requested.copy()
            if agent.memory in BANK_MODES:
                for j, r in enumerate(plan.regions):
                    prev = prior_detail(r.box, agent.requested)
                    if prev is not None:
                        reused[j] = dict(index=j, **r.model_dump(), inside=prev)
                if reused:
                    content.append(
                        text(
                            dict(
                                reuse_native=list(reused.values()),
                                detail_rounds_remaining=remaining,
                            )
                        )
                    )
                    agent.log(
                        "native_reuse",
                        dict(
                            round=i + 1,
                            links=[dict(box=r["box"], inside=r["inside"]) for r in reused.values()],
                        ),
                    )
            for j, r in enumerate(plan.regions):
                if j in reused:
                    continue
                agent.check()
                label = dict(r.model_dump(), detail_rounds_remaining=remaining, native=True)
                box = r.box
                if agent.memory == "strip_geometry":
                    match = fresh_strip(box, earlier)
                    if match:
                        box, prior = match
                        label.update(
                            box=box,
                            requested_box=r.box,
                            previous_native_box=prior,
                            instruction="Use this native crop with the earlier native view for the full requested box. Coordinates are absolute.",
                        )
                        agent.log("native_strip", dict(requested=r.box, sent=box, prior=prior))
                agent.requested.add(tuple(box))
                content.extend(
                    pixels(
                        agent.source.crop(box),
                        label,
                    )
                )
        del content
        return self.finish(agent, plan, validate)

    def finish(self, agent, plan, validate):
        size = agent.source.size
        inv = check_plan(plan, agent.notes, size)
        agent.log("stage", dict(candidate=1, checks=["add", "remove"]), "visual_review")
        preview, _, _ = render(agent.source, inv, agent.check, trace_banks=True)
        reviewed = self.review(agent, plan, preview, validate)
        if reviewed is not plan:
            inv = check_plan(reviewed, agent.notes, size)
        agent.log(
            "inventory",
            dict(
                candidate=1,
                roads=len(inv["roads"]),
                unresolved=len(inv["unresolved"]),
                sha256=fingerprint(inv),
            ),
        )
        return inv

    def conflicts(self, mask):
        """Sample only the central part of a transverse span, not noisy boundary pixels."""
        for s, n in self.sections:
            points = np.rint(np.linspace(s.a, s.b, 11)[2:-2]).astype(int)
            absent = mask[points[:, 1], points[:, 0]] == 0
            if absent.sum() >= 3:
                missing = points[absent]
                at = missing[len(missing) // 2].tolist()
                width = round(math.dist(s.a, s.b))
                yield (2 + n, int(absent.sum()) * min(width, 500)), "add", at, "cross_section"
        for x, y in sorted(self.protected):
            if mask[y, x]:
                yield (4, 1), "remove", [x, y], "protected_interior"

    @staticmethod
    def nominate(items, size, action, at, reason):
        x, y = at
        w, h = size
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Point beyond the sheet")
        side = 2560 if action == "add" else 1792
        left = max(0, min(x - side // 2, w - side))
        top = max(0, min(y - side // 2, h - side))
        box = [left, top, min(w, left + side), min(h, top + side)]
        items.append(dict(target=len(items) + 1, action=action, at=at, box=box, check=reason))

    def risks(self, agent, plan, mask, *, reserve=None):
        h, w = mask.shape
        grid = np.uint8(mask[::STEP, ::STEP] > 0)
        paint = _paint(agent.source, grid) if grid.any() else np.zeros_like(grid)
        risks = list(self.conflicts(mask))
        if grid.any():
            risks.extend(
                (priority, action, list(at), "ink_overlap")
                for priority, action, at in _intrusions(grid, paint)
            )
            risks.extend(
                (priority, action, list(at), "open_question")
                for priority, action, at in _unexplained(
                    grid, paint, plan.unresolved, reserve=reserve
                )
            )
        return risks, paint

    def targets(self, agent, plan, mask):
        risks, paint = self.risks(agent, plan, mask)
        # Reserve two slots per direction. A cluster of colored roofs must not
        # consume the budget for checking an unpainted approach (or vice versa).
        items = []
        for kind in ("add", "remove"):
            selected = []
            for _, action, at, reason in sorted(risks, reverse=True):
                if kind != action or any(math.dist(at, p) < 480 for p in selected):
                    continue
                self.nominate(items, agent.source.size, action, at, reason)
                selected.append(at)
                if len(selected) == 2:
                    break
        return items, paint

    @staticmethod
    def review_views(agent, mask, items):
        header = dict(
            native_wh=list(agent.source.size),
            targets=items,
            checks=["missing streets", "excess into buildings or enclosed blocks"],
        )
        content = [
            text(header),
            *_paired_view(agent.source, mask, [0, 0, *agent.source.size], 0, 1600),
        ]
        boxes = {}
        for t in items:
            boxes.setdefault(tuple(t["box"]), []).append(t["target"])
        for box, ids in boxes.items():
            agent.check()
            content.extend(_paired_view(agent.source, mask, list(box), ids, 1440))

        return content

    def ask(self, agent, mask, items):
        guide = "\n\n".join(
            (ROOT / "policy" / f"{p}.txt").read_text().strip() for p in ("evidence", "crosscheck")
        )
        tool = "review_geometry"
        tools = [
            function_tool(
                tool, Audit, "Check omissions and overdraw independently. Omit doubtful patches."
            )
        ]
        # The independent overview may reveal something neither the initial
        # measurements nor the color detector noticed. A point only earns a
        # new pair of views. It can never authorize a pixel change.
        locate = "inspect_discrepancy"
        request = function_tool(
            locate,
            Reopen,
            "Zoom into a substantial unlisted error before judging. Use null for the other direction.",
        )
        for i in range(2):
            step = f"geometry_review.{i}"
            offered = tools if i else [*tools, request]
            views = self.review_views(agent, mask, items)
            try:
                answer = agent.gateway.call(step, guide, views, offered, 4608)
            except OPTIONAL_FAILURES as error:
                return None, skipped(agent, step, error)
            try:
                name = answer["name"]
                agent.log(
                    "proposal",
                    dict(step=step, tool=name if name in (locate, tool) else "forbidden"),
                )
                if not i and name == locate:
                    extra = Reopen.model_validate(answer["arguments"])
                    new = list(items)
                    for action, at in (("add", extra.missing), ("remove", extra.excess)):
                        if at and not any(
                            t["action"] == action and math.dist(t["at"], at) < 120 for t in items
                        ):
                            self.nominate(new, agent.source.size, action, at, "overview")
                    if len(new) == len(items):
                        raise ValueError("No new location")
                    items[:] = new
                elif name == tool:
                    audit = Audit.model_validate(answer["arguments"])
                    audit.validate_targets(items, agent.source.size)
                else:
                    raise ValueError("Unexpected tool")
            except (KeyError, TypeError, ValueError):
                return None, skipped(agent, step, UnusableToolOutput())
            agent.log(
                "tool_valid",
                dict(step=step, tool=name, input_sha256=fingerprint(answer["arguments"])),
            )
            if name == tool:
                return audit, "completed"
        raise RuntimeError("Review bound reached")

    def checked_edit(self, plan, draft, paint, target, edit, validate):
        """Both review strategies enforce the same connectivity and memory invariants."""
        revised, updated = _apply(plan, draft, paint, target, edit, validate, strict=True)
        if any(
            updated[y // STEP, x // STEP] and not draft[y // STEP, x // STEP]
            for x, y in self.protected
        ):
            raise ValueError("New coverage of protected point")
        for s, n in self.sections:
            if n != 2:
                continue
            x, y = ((a + b) // (2 * STEP) for a, b in zip(s.a, s.b, strict=True))
            if draft[y, x] and not updated[y, x]:
                raise ValueError("Would cut a supported cross section")
        return revised, updated

    def review(self, agent, plan, mask, validate):
        start = time.monotonic()
        agent.check()
        items, paint = self.targets(agent, plan, mask)
        original = plan
        result, outcome = self.ask(agent, mask, items)
        decisions = [dict(t, outcome="declined" if result else outcome) for t in items]
        if result is not None:
            for box in result.unresolved:
                agent.guard_alerts.append(
                    alert("uncertain", "Inspect unresolved street or wall.", box)
                )
            # Use the actual rendered union to identify questions. Apply the
            # validated edits in inventory space, preserving snapping on re-render.
            draft = _draft(plan, paint.shape)
            for e in (*result.add, *result.remove):
                agent.check()
                d = decisions[e.target - 1]
                try:
                    revised, updated = self.checked_edit(plan, draft, paint, d, e, validate)
                    plan, draft = revised, updated
                except ValueError:
                    d["outcome"] = "rejected"
                else:
                    d["outcome"] = "accepted"
                agent.guard_alerts.append(
                    alert("boundary", f"Inspect {d['action']} review ({d['outcome']}).", d["box"])
                )
        agent.log(
            "geometry_review",
            dict(
                seconds=round(time.monotonic() - start, 4),
                mask_sha256=hashlib.sha256(memoryview(mask)).hexdigest(),
                draft_sha256=fingerprint(original.model_dump()),
                outcome=outcome,
                items=decisions,
                missing_checked=result is not None,
                excess_checked=result is not None,
            ),
        )
        return plan

    def final_check(self, mask, log):
        issues = list(self.conflicts(mask))
        log(
            "geometry_checked",
            dict(
                missing=sum(i[1] == "add" for i in issues),
                excess=sum(i[1] == "remove" for i in issues),
            ),
        )
        return [
            alert(
                "uncertain",
                f"Recheck {reason} for possible {kind}.",
                padded_box([at], mask.shape[::-1], 240),
            )
            for _, kind, at, reason in issues
        ]
