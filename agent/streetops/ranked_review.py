"""One bounded review turn. Retrieval locates windows; edits must locate real changes."""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from functools import cache
from typing import Annotated

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import BANK_MODES, BOUNDED_MODES, ROOT
from .contracts import Id, Model, Point, Ring, Text, function_tool
from .focus import STEP, _draft
from .geometry_memory import Edit, GeometryMemory
from .masks import fingerprint
from .provider import OPTIONAL_FAILURES, UnusableToolOutput, pixels, skipped, text
from .render import _gray, alert
from .review_support import check_addition

Window = Annotated[int, Field(ge=1, le=4)]


class LocatedPatch(Model):
    target: Window
    name: Id
    evidence: Text
    at: Point
    polygon: Ring


class LocalReview(Model):
    missing: Text
    excess: Text
    add: list[LocatedPatch] = Field(max_length=3)
    remove: list[LocatedPatch] = Field(max_length=3)
    unresolved: list[Window] = Field(max_length=4)


def _rank(risks, size, width, paint):
    """Estimate exposed area in native square pixels, then diversify evidence sources."""
    w, h = size
    for (confidence, amount), action, point, reason in risks:
        x, y = point
        if reason == "cross_section":
            # amount = missing samples * section length. Estimate a single
            # road width of longitudinal support. Ink increases confidence.
            area = amount / 7 * width * (confidence / 4)
        elif reason == "protected_interior":
            # A survey point is weak without independent local tint.
            a, b = x // STEP, y // STEP
            r = max(1, round(width / (4 * STEP)))
            tint = paint[max(0, b - r) : b + r + 1, max(0, a - r) : a + r + 1].mean()
            area = width**2 * (0.1 + float(tint))
        else:
            # _unexplained reports native area, _intrusions reports grid cells.
            area = amount * (STEP**2 if reason == "ink_overlap" else 1)
        border = min(x, y, w - 1 - x, h - 1 - y)
        score = area * (0.25 + 0.75 * min(1, border / width))
        yield dict(action=action, at=list(point), check=reason, score=round(score, 2))


def _select(ranked, action):
    """Up to two distinct sites: one area and one observation when available."""
    ordered = sorted(
        (r for r in ranked if r["action"] == action),
        # Reserve one existing window for a bank visibly buried under the
        # preview. Rejected edit order alone must not crowd out this signal.
        key=lambda r: (r["check"] != "internal_bank", -r["score"], r["check"], tuple(r["at"])),
    )
    if not ordered:
        return []
    first = ordered[0]
    rest = [r for r in ordered[1:] if math.dist(first["at"], r["at"]) >= 480]
    if not rest:
        return [first]
    areas = {"open_question", "ink_overlap"}
    other = next((r for r in rest if (r["check"] in areas) != (first["check"] in areas)), rest[0])
    return [first, other]


def _covered(points, boxes):
    return {
        i
        for i, risk in enumerate(points)
        for x, y in [risk["at"]]
        if any(a <= x < c and b <= y < d for a, b, c, d in boxes)
    }


def _widen(points, boxes, window, centers):
    """Keep the first view and every covered risk. Rank only positive marginal gains."""
    seen = _covered(points, boxes)
    scored = []
    for center in centers:
        box = window(center)
        proposed = [boxes[0], box]
        hit = _covered(points, proposed)
        if not seen < hit:
            continue
        new = [points[i] for i in sorted(hit - seen)]
        gain = math.fsum(r["score"] for r in new)
        if gain <= 0:
            continue
        a, b, c, d = box
        offset = math.fsum(r["score"] * math.dist(r["at"], ((a + c) / 2, (b + d) / 2)) for r in new)
        scored.append((-gain, offset, box, center))
    if scored:
        return min(scored)[-1]
    return None


def _broaden(items, ranked, size):
    """A new centre must be a real risk of the same direction. Keep the visual budget."""

    result = list(items)
    changes = []
    for action in ("add", "remove"):
        group = [t for t in result if t["action"] == action]
        points = sorted(
            (r for r in ranked if r["action"] == action),
            key=lambda r: (-r["score"], r["check"], tuple(r["at"])),
        )
        boxes = [t["box"] for t in group]
        seen = _covered(points, boxes)
        stat = dict(action=action, candidates=len(points), before=len(seen), after=len(seen))
        changes.append(stat)
        if len(boxes) != 2 or len(seen) == len(points):
            continue

        def window(center, direction=action):
            out = []
            GeometryMemory.nominate(out, size, direction, center, "")
            return out[0]["box"]

        remaining = [p for i, p in enumerate(points) if i not in seen]
        center = _widen(points, boxes, window, (p["at"] for p in remaining))
        if center is None:
            continue
        risk = next(p for p in remaining if p["at"] == center)
        old = group[1]
        slot = old["target"] - 1
        candidate = list(result)
        candidate[slot] = dict(risk, box=window(center), target=old["target"])
        if _presentations(result) == _presentations(candidate):
            result = candidate
            stat.update(
                original=old["box"],
                replacement=result[slot]["box"],
                after=len(_covered(points, [boxes[0], result[slot]["box"]])),
            )
    return result, changes


def _nominations(ranked, size):
    items = []
    for action in ("add", "remove"):
        for t in _select(ranked, action):
            GeometryMemory.nominate(items, size, action, t["at"], t["check"])
            items[-1]["score"] = t["score"]
    return items


def _presentations(items):
    return sorted(_display(b) for b in {tuple(t["box"]) for t in items})


def _give_room(items, ranked, size, radius):
    """A seed on the last displayed pixel cannot show both sides of a wall.

    Move as little as possible. Never strand any other visible same-action
    seed. An infeasible axis stays where it was.
    """
    result = []
    for t in items:
        box = t["box"]
        points = [p for p in ranked if p["action"] == t["action"]]
        hits = [points[i]["at"] for i in _covered(points, [box])]
        moved = list(box)
        for dim, limit in enumerate(size):
            span = box[dim + 2] - box[dim]
            low = max(0, max(p[dim] for p in hits) + radius + 1 - span)
            high = min(limit - span, min(p[dim] for p in hits) - radius)
            # At the actual page edge, only the in-bounds context can be preserved.
            low = min(limit - span, low)
            high = max(0, high)
            if low <= high:
                origin = max(low, min(box[dim], high))
                moved[dim], moved[dim + 2] = origin, origin + span
        result.append(dict(t, box=moved))
    return result if _presentations(result) == _presentations(items) else items


def _retains(old, new, risks, radius):
    """Protect an actual neighbourhood of each original hit, separately per direction."""
    if _presentations(old) != _presentations(new):
        return False
    for point in risks:
        x, y = point["at"]
        action = point["action"]
        for t in old:
            a, b, c, d = t["box"]
            if t["action"] != action or not (a <= x < c and b <= y < d):
                continue
            if not any(
                u <= max(a, x - radius)
                and v <= max(b, y - radius)
                and w >= min(c, x + radius + 1)
                and h >= min(d, y + radius + 1)
                for q in new
                if q["action"] == action
                for u, v, w, h in [q["box"]]
            ):
                return False
    return True


def _bounded(items, ranked, extra, size, width):
    """A new risk can replace a redundant view, never buy another one."""
    radius = math.ceil(width / 2)
    baseline = _give_room(items, ranked, size, radius)
    expanded = ranked + extra
    if extra:
        group = _broaden(_nominations(expanded, size), expanded, size)[0]
        proposal = _give_room(group, expanded, size, radius)
        added = [p for p in extra if p["score"] > 0]
        before = _covered(added, [t["box"] for t in baseline if t["action"] == "add"])
        after = _covered(added, [t["box"] for t in proposal if t["action"] == "add"])
        if after - before and _retains(baseline, proposal, ranked, radius):
            return proposal
    return baseline


def _display(box):
    # The model sees one coordinate system per pair. Letterboxing and origin
    # offsets are never inferred by the model.
    a, b, c, d = box
    return [math.ceil((c - a) / 2), math.ceil((d - b) / 2)]


def _map(point, box, *, native):
    a, b, c, d = box
    size = _display(box)
    mapped = []
    for p, start, end, n in zip(point, (a, b), (c, d), size, strict=True):
        if native:
            if not 0 <= p < n:
                raise ValueError("Outside local view")
            mapped.append(start + round(p * (end - start - 1) / max(1, n - 1)))
        else:
            mapped.append(round((p - start) * (n - 1) / max(1, end - start - 1)))
    return mapped


def _views(agent, mask, targets):
    """The overview is for context. Only local pairs accept coordinates."""

    def view(box, size, ids):
        image = agent.source.crop(box).resize(size, Image.Resampling.LANCZOS)
        meta = dict(targets=ids, display_wh=list(size))
        if ids:
            yield from pixels(image, dict(meta, view="clean"))
        a, b, c, d = box
        layer = Image.fromarray(mask[b:d, a:c]).resize(size, Image.Resampling.BOX)
        image.paste((12, 104, 255), mask=layer.point(lambda v: v * 0.46))
        yield from pixels(image, dict(meta, view="blue draft" if ids else "overview only"))

    panels = {}
    local = []
    for t in targets:
        box = t["box"]
        panels.setdefault(tuple(box), []).append(t["target"])
        local.append(
            dict(
                target=t["target"],
                action=t["action"],
                hint=_map(t["at"], box, native=False),
                display_wh=_display(box),
            )
        )
        if t.get("check") == "internal_bank":
            local[-1]["inspect"] = (
                "The preview crosses a solid line. Inspect BOTH sides on the clean scan. "
                "Remove a false link through a closed block up to the printed bank. "
                "Preserve true junctions and divided roads. Decline if uncertain."
            )
    yield text(dict(targets=local, checks=["missing streets", "excess on blocks"]))
    w, h = agent.source.size
    scale = min(1, 1024 / max(w, h))
    yield from view((0, 0, w, h), (max(1, round(w * scale)), max(1, round(h * scale))), [])
    for box, ids in panels.items():
        agent.check()
        yield from view(box, tuple(_display(box)), ids)


def _locate(patch, target, slot):
    box = target["box"]
    point = _map(patch.at, box, native=True)
    polygon = [_map(p, box, native=True) for p in patch.polygon]
    if cv2.pointPolygonTest(np.int32(polygon), tuple(point), False) < 0:
        raise ValueError("Anchor outside proposed polygon")
    # Distinct inventory IDs even for opposite sides of the same window.
    edit = Edit(target=slot, name=patch.name, evidence=patch.evidence, polygon=polygon)
    return dict(target, at=point), edit


def _verify_delta(target, draft, updated, preview, paint):
    """A moved anchor must still describe a real change in both mask and plan."""
    change = draft ^ updated
    x, y = target["at"]
    a, b, c, d = target["box"]
    u, v = x // STEP, y // STEP
    radius = max(2, round(min(c - a, d - b) * 0.02 / STEP))
    near = np.s_[max(0, v - radius) : v + radius + 1, max(0, u - radius) : u + radius + 1]
    add = target["action"] == "add"
    intended = change[near] & (updated[near] if add else draft[near])
    if not (intended & (preview[near] == (0 if add else 255))).any():
        raise ValueError("Anchor misses visible change")
    left, top, w, h = cv2.boundingRect(change)
    if (
        left < a // STEP
        or top < b // STEP
        or left + w > math.ceil(c / STEP)
        or top + h > math.ceil(d / STEP)
    ):
        raise ValueError("Change escapes local view")
    if add:
        # A large open gap can dilute the color fraction of a smaller building.
        # Do not let a coherent, deep incursion pass on a low global ratio.
        region = np.s_[top : top + h, left : left + w]
        tinted = change[region] & paint[region]
        if tinted.any() and cv2.distanceTransform(np.pad(tinted, 1), cv2.DIST_L2, 5).max() >= 5:
            raise ValueError("Deep colored interior")


class RankedGeometryMemory(GeometryMemory):
    def targets(self, agent, plan, mask):
        mode = getattr(agent, "memory", None)
        reserve = [] if mode in BOUNDED_MODES else None
        risks, paint = self.risks(agent, plan, mask, reserve=reserve)
        spans = [math.dist(s.a, s.b) for s, n in self.sections if n == 2]
        width = float(np.median(spans)) if spans else min(agent.source.size) / 40
        width = max(STEP, min(width, min(agent.source.size) / 8))
        ranked = list(_rank(risks, agent.source.size, width, paint))
        size = agent.source.size
        items = _nominations(ranked, size)
        if mode in BANK_MODES:
            items, changes = _broaden(items, ranked, size)
            agent.log("review_coverage", dict(directions=changes))
        if reserve is not None:
            extra = list(
                _rank(
                    [(priority, kind, list(at), "open_question") for priority, kind, at in reserve],
                    size,
                    width,
                    paint,
                )
            )
            chosen = _bounded(items, ranked, extra, size, width)
            agent.log(
                "review_context",
                dict(
                    recovered=len(extra),
                    before=[t["box"] for t in items],
                    after=[t["box"] for t in chosen],
                    radius=math.ceil(width / 2),
                ),
            )
            items = chosen
            ranked.extend(extra)
        agent.log(
            "geometry_retrieval",
            dict(
                candidates=len(ranked),
                width=round(width, 1),
                selected=len(items),
                shortlist=sorted(ranked, key=lambda q: -q["score"])[:12],
            ),
        )
        return items, paint

    def ask(self, agent, mask, items):
        step = "geometry_review.0"
        guide = "\n\n".join(
            (ROOT / "policy" / f"{p}.txt").read_text().strip() for p in ("evidence", "relocate")
        )
        if getattr(agent, "memory", None) in BOUNDED_MODES:
            guide += "\n\n" + (ROOT / "policy" / "infill.txt").read_text().strip()
        tool = "review_geometry"
        spec = function_tool(
            tool,
            LocalReview,
            "Locate genuine changes in the displayed close-ups. Check both omissions and excess.",
        )
        try:
            answer = agent.gateway.call(step, guide, list(_views(agent, mask, items)), [spec], 4096)
        except OPTIONAL_FAILURES as error:
            return None, skipped(agent, step, error)
        try:
            name = answer["name"]
            agent.log("proposal", dict(step=step, tool=tool if name == tool else "forbidden"))
            if name != tool:
                raise ValueError("Unexpected tool")
            result = LocalReview.model_validate(answer["arguments"])
            for action in ("add", "remove"):
                for p in getattr(result, action):
                    if p.target > len(items) or action != items[p.target - 1]["action"]:
                        raise ValueError("Unknown or reversed target")
            if any(k > len(items) for k in result.unresolved):
                raise ValueError("Unknown target")
        except (KeyError, TypeError, ValueError):
            return None, skipped(agent, step, UnusableToolOutput())
        agent.log(
            "tool_valid", dict(step=step, tool=tool, input_sha256=fingerprint(answer["arguments"]))
        )
        return result, "completed"

    def checked_patch(self, agent, plan, draft, paint, located, edit, validate, mask, gray, info):
        revised, updated = self.checked_edit(plan, draft, paint, located, edit, validate)
        _verify_delta(located, draft, updated, mask[::STEP, ::STEP], paint)
        if getattr(agent, "memory", None) in BOUNDED_MODES and located["action"] == "add":
            info["support"] = []
            check_addition(gray(), mask, plan, revised, located, self.protected, info["support"])
        return revised, updated

    def review(self, agent, plan, mask, validate):
        start = time.monotonic()
        agent.check()
        items, paint = self.targets(agent, plan, mask)
        original = plan
        result, outcome = self.ask(agent, mask, items)
        decisions = [dict(t, outcome="declined" if result else outcome) for t in items]
        attempts = []
        if result is not None:
            for idx in sorted(set(result.unresolved)):
                agent.guard_alerts.append(
                    alert("uncertain", "Check unresolved window.", items[idx - 1]["box"])
                )
            draft = _draft(plan, paint.shape)

            @cache
            def gray():
                return _gray(agent.source)

            seen = Counter()
            for slot, p in enumerate((*result.add, *result.remove), 1):
                agent.check()
                d = decisions[p.target - 1]
                seen[p.target] += 1
                info = dict(target=p.target, slot=slot, action=d["action"], outcome="rejected")
                try:
                    if seen[p.target] > 2:
                        raise ValueError("At most two patches per target")
                    located, edit = _locate(p, d, slot)
                    info.update(
                        at=located["at"], distance=round(math.dist(d["at"], located["at"]), 1)
                    )
                    revised, updated = self.checked_patch(
                        agent, plan, draft, paint, located, edit, validate, mask, gray, info
                    )
                except ValueError as error:
                    info["reason"] = str(error)[:128]
                    if d["outcome"] != "accepted":
                        d["outcome"] = "rejected"
                else:
                    plan, draft = revised, updated
                    info["outcome"] = d["outcome"] = "accepted"
                attempts.append(info)
                agent.guard_alerts.append(
                    alert(
                        "boundary", f"Inspect {d['action']} review ({info['outcome']}).", d["box"]
                    )
                )
        agent.log(
            "geometry_review",
            dict(
                seconds=round(time.monotonic() - start, 4),
                mask_sha256=hashlib.sha256(memoryview(mask)).hexdigest(),
                draft_sha256=fingerprint(original.model_dump()),
                outcome=outcome,
                items=decisions,
                patches=attempts,
                missing_checked=result is not None,
                excess_checked=result is not None,
            ),
        )
        return plan
