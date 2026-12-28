"""Use the draft to find unanswered locations in the survey and conflicts with scan ink."""

import re
import time

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import NETWORK_GUARDS
from .contracts import Exclusion, Model, function_tool
from .masks import fingerprint
from .provider import OPTIONAL_FAILURES, UnusableToolOutput, pixels, skipped, text
from .render import _simple_change, alert
from .self_review import _severs
from .sketch import ATLAS_DESCRIPTION, Course, InferredStart, Sketch

STEP = 4
# A street word at the start of a note can earn a look even when the survey
# initially called it an obstacle. Neither the note nor the verdict is sent.
_ROUTE = re.compile(
    r"\b(st|street|alley|lane|ln|road|rd|ave|avenue|court|place|passage|branch|connector|way)\b",
    re.I,
)


class Patch(Course):
    target: int = Field(ge=1, le=3)


class Updates(Model):
    edits: list[Patch] = Field(max_length=3)


def _fill(mask, polygon, value):
    cv2.fillPoly(mask, [np.int32(polygon) // STEP], value)


def _paint(image, draft):
    """Measure local tint relative to this scan's light road paper. A cue only."""
    small = image.resize(draft.shape[::-1], Image.Resampling.BOX)
    luma, a, b = cv2.split(cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB))
    paper = (draft > 0) & (luma >= np.percentile(luma[draft > 0], 25))
    distance = np.hypot(*(v.astype(np.float32) - np.float32(np.median(v[paper])) for v in (a, b)))
    tinted = np.uint8((distance > max(9, 3 * np.percentile(distance[paper], 65))) & (luma >= 100))
    density = cv2.boxFilter(tinted, cv2.CV_16U, (7, 7), normalize=False)
    return cv2.morphologyEx(
        np.uint8(density >= 28),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )


def _leads(draft, paint, survey):
    """Route lookup by distance. Require nearby context and a material disagreement."""
    distance = cv2.distanceTransform(1 - draft, cv2.DIST_L2, 5)
    for p in survey.landmarks:
        named = bool(_ROUTE.search(" ".join(p.evidence.split()[:5])))
        if p.kind != "street" and not named:
            continue
        x, y = p.at
        a, b = x // STEP, y // STEP
        gap = distance[b, a] * STEP
        if 36 <= gap <= 1050 and not paint[b, a]:
            yield (int(named) + 1, min(int(gap), 350)), "add", (x, y)


def _intrusions(draft, paint):
    # The edge of the scan is a boundary too. A flush crop does not imply deep overlap.
    inside = cv2.distanceTransform(np.pad(draft, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    deep = np.uint8((paint > 0) & (inside >= 4))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(deep, 8)
    for i in range(1, n):
        x, y, w, h, count = map(int, stats[i])
        if count < 320:
            continue
        tile = np.s_[y : y + h, x : x + w]
        delta = inside[tile] * (labels[tile] == i)
        v, u = np.unravel_index(delta.argmax(), delta.shape)
        if delta[v, u] >= 12:
            yield (3, count), "remove", (int(x + u) * STEP, int(y + v) * STEP)


def _draft(plan, shape):
    draft = np.zeros(shape, np.uint8)
    for r in plan.roads:
        _fill(draft, r.polygon, 1)
    for e in plan.exclusions:
        _fill(draft, e.polygon, 0)
    return draft


def _unexplained(draft, paint, issues, *, reserve=None):
    """Recover inspection locations from uncovered areas, never from issue text."""
    gap = cv2.distanceTransform(1 - draft, cv2.DIST_L2, 5) * STEP
    for issue in issues:
        if not issue.box:
            continue
        a, b, c, d = issue.box
        x, y = a // STEP, b // STEP
        window = np.s_[y : (d + STEP - 1) // STEP, x : (c + STEP - 1) // STEP]
        free = (draft[window] == 0) & (paint[window] == 0)
        distance = gap[window]
        if not free.size or distance.min() > 450:
            continue
        # Keep the old candidate set for a matched view budget. Crowded boxes can
        # still contain a large absolute gap, e.g. a junction between two blocks.
        crowded = free.mean() < 0.35
        if crowded and reserve is None:
            continue
        valid = free & (distance >= 36) & (distance <= 1050)
        area = cv2.countNonZero(np.uint8(valid)) * STEP**2
        if area < 12000:
            continue
        # Choose actual paper near the box center. Long boxes often include
        # several mouths separated by ink or an already explained crossing.
        v, u = np.nonzero(valid[::3, ::3])
        if not len(u):
            continue
        v, u = 3 * v, 3 * u
        i = np.argmin((u - free.shape[1] / 2) ** 2 + (v - free.shape[0] / 2) ** 2)
        point = (int(x + u[i]) * STEP, int(y + v[i]) * STEP)
        candidate = ((1, min(area, 1000000)), "add", point)
        if crowded:
            reserve.append(candidate)
        else:
            yield candidate


def targets(image, plan, survey, *, strategy="focused"):
    """Select at most three localized checks, including at most one paint conflict."""
    revisit = strategy in ("revisit", "network")
    w, h = image.size
    draft = _draft(plan, ((h + STEP - 1) // STEP, (w + STEP - 1) // STEP))
    if not draft.any() or min(w, h) < 256:
        return draft, None, []
    paint = _paint(image, draft)
    risks = [] if revisit else sorted(_intrusions(draft, paint), reverse=True)[:1]
    if strategy != "network":
        risks.extend(sorted(_leads(draft, paint, survey), reverse=True))
    if revisit:
        # Issue geometry can justify inspection. Keep the original verdict private.
        risks.extend(sorted(_unexplained(draft, paint, plan.unresolved), reverse=True))
    selected = []
    for _, action, (x, y) in risks:
        if any(
            q["action"] == action and (q["at"][0] - x) ** 2 + (q["at"][1] - y) ** 2 < 480**2
            for q in selected
        ):
            continue
        size = 3328 if revisit else 2560
        left = max(0, min(x - size // 2, w - size))
        top = max(0, min(y - size // 2, h - size))
        box = [left, top, min(w, left + size), min(h, top + size)]
        selected.append(dict(target=len(selected) + 1, action=action, at=[x, y], box=box))
        if len(selected) == 3:
            break
    return draft, paint, selected


def _inputs(image, draft, items, *, network=False):
    def view(im, target, kind, box):
        return pixels(im, dict(target=target, view=kind, box=box, display_wh=list(im.size)))

    yield text(dict(native_wh=list(image.size), targets=items))
    # The overview conveys connectivity. Always retain an unpainted scan
    # for each distinct search window, even when several leads share one.
    seen = set()
    if network:
        overview = image.copy()
        overview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        shade = Image.fromarray(draft * 110).resize(overview.size, Image.Resampling.NEAREST)
        overview.paste((16, 110, 255), mask=shade)
        yield from view(overview, 0, "draft network", [0, 0, *image.size])
    for item in items:
        a, b, c, d = item["box"]
        if network:
            if tuple(item["box"]) in seen:
                continue
            seen.add(tuple(item["box"]))
        source = image.crop(item["box"])
        source.thumbnail((1560, 1560), Image.Resampling.LANCZOS)
        yield from view(source, item["target"], "scan", item["box"])
        if network:
            continue
        hint = source.copy()
        hint.thumbnail((700, 700))
        region = Image.fromarray(
            draft[b // STEP : (d + STEP - 1) // STEP, a // STEP : (c + STEP - 1) // STEP] * 110
        )
        shade = region.resize(hint.size, Image.Resampling.NEAREST)
        hint.paste((16, 110, 255), mask=shade)
        yield from view(hint, item["target"], "approximate draft", item["box"])


def _reconcile(plan, region, paint, box):
    """A prior negative decision about this same course must be revisable.

    Remove at most one exclusion if the two shapes agree and doing so cannot
    expose a different road away from the proposal. Keep ambiguous conflicts
    for inspection. All comparisons use the same draft grid.
    """
    a, b, c, d = box
    matched = None
    blocked = np.zeros_like(region)
    for i, e in enumerate(plan.exclusions):
        blocked.fill(0)
        _fill(blocked, e.polygon, 1)
        common = cv2.countNonZero(blocked & region)
        if not common:
            continue
        if (
            matched is not None
            or 2 * common <= cv2.countNonZero(blocked | region)
            or any(not (a <= u <= c and b <= v <= d) for u, v in e.polygon)
            or cv2.countNonZero(blocked & paint) > 0.03 * cv2.countNonZero(blocked)
        ):
            raise ValueError("Ambiguous or painted exclusion")
        existing = np.zeros_like(region)
        for road in plan.roads:
            _fill(existing, road.polygon, 1)
        collateral = existing & blocked & (1 - region)
        rim = cv2.dilate(region, np.ones((3, 3), np.uint8))
        if (collateral & ((1 - rim) | paint)).any():
            raise ValueError("Would uncover an unrelated area")
        matched = i
    if matched is not None:
        plan.exclusions.pop(matched)


def _apply(plan, draft, paint, item, edit, validate, *, strict=False):
    """Limit each proposed footprint to its window, anchor and assigned operation."""
    x, y, u, v = item["box"]
    if any(not (x <= p[0] <= u and y <= p[1] <= v) for p in edit.polygon):
        raise ValueError("Outside review window")
    road = (
        Sketch[InferredStart](
            roads=[edit.expand(edit.target)], exclusions=[], aliases=[], dismissed=[], unresolved=[]
        )
        .to_plan()
        .roads[0]
    )
    pts = np.int32(road.polygon)
    if not _simple_change(pts, pts, range(len(pts))):
        raise ValueError("Non-simple polygon")
    region = np.zeros_like(draft)
    _fill(region, road.polygon, 1)
    add = item["action"] == "add"
    change = region & ((1 - draft) if add else draft)
    area = cv2.countNonZero(change)
    a, b = (t // STEP for t in item["at"])
    if (
        not 60 <= area <= min(draft.size * 0.04, cv2.countNonZero(draft) * 0.25)
        or not change[max(0, b - 30) : b + 31, max(0, a - 30) : a + 31].any()
    ):
        raise ValueError("Unrelated, negligible or oversized change")
    colored = cv2.countNonZero(change & paint) / area
    revised = plan.model_copy(deep=True)
    if add:
        if colored > 0.12 or not (region & draft).any():
            raise ValueError("Unconnected or colored addition")
        _reconcile(revised, region, paint, item["box"])
        road.id = f"focus-{edit.target}"
        revised.roads.append(road)
    else:
        left, top, w, h = cv2.boundingRect(change)
        crop = np.s_[max(0, top - 48) : top + h + 48, max(0, left - 48) : left + w + 48]
        if (
            colored < 0.4
            or any(len(p) != 2 for p in edit.polygon)
            or _severs(draft[crop], (draft ^ change)[crop])
        ):
            raise ValueError("Unconfirmed or severing removal")
        if strict:
            from .topology import cut, protected_ports

            ports = [line // STEP for line in protected_ports([r.model_dump() for r in plan.roads])]
            if cut(
                draft[crop],
                (draft ^ change)[crop],
                ports=ports,
                origin=(crop[1].start, crop[0].start),
                coarse=True,
            ):
                raise ValueError("Unsafe removal at a junction, loop or narrow neck")
        revised.exclusions.append(Exclusion(polygon=road.polygon, radius=0, evidence=edit.evidence))
    validate(revised)
    updated = (
        _draft(revised, draft.shape)
        if len(revised.exclusions) < len(plan.exclusions)
        else draft ^ change
    )
    if strict:
        from .topology import NEIGHBORS, decks

        # Exclusion reconciliation can restore more than the proposed patch.
        # Check the actual change, including contact with a separate deck.
        bridges = list(decks([r.model_dump() for r in plan.roads]))
        if bridges:
            protected = np.zeros_like(updated)
            for ring in bridges:
                _fill(protected, ring, 1)
            if (cv2.dilate(updated ^ draft, NEIGHBORS) & protected).any():
                raise ValueError("Cannot infer a connection across a deck")
    if strict and add:
        from .topology import expansion

        left, top, w, h = cv2.boundingRect(draft ^ updated)
        crop = np.s_[max(0, top - 48) : top + h + 48, max(0, left - 48) : left + w + 48]
        if expansion(draft[crop], updated[crop]):
            raise ValueError("Unstable connection or swallowed block")
    return revised, updated


def focus(agent, plan, survey, validate, guide):
    """One optional call on disagreements only. Keep the validated draft on abstention."""
    start = time.monotonic()
    agent.check()
    strategy = "network" if agent.guard in NETWORK_GUARDS else agent.guard
    draft, paint, items = targets(agent.source, plan, survey, strategy=strategy)
    if agent.guard == "bank_review" and items and not any(q["action"] == "add" for q in items):
        # A color cue alone can wait for the post-render wall check.
        agent.log("focus_deferred", dict(count=len(items), reason="paint_only"))
        items = []
    decisions = [dict(**q, outcome="declined") for q in items]
    if items:
        tool, step = "adjust_focus", "focus.0"
        tools = [
            function_tool(
                tool, Updates, "Return edits only for confirmed targets. " + ATLAS_DESCRIPTION
            )
        ]
        agent.check()
        try:
            answer = agent.gateway.call(
                step,
                guide,
                list(_inputs(agent.source, draft, items, network=strategy == "network")),
                tools,
                3584,
            )
        except OPTIONAL_FAILURES as exc:
            reason = skipped(agent, step, exc)
            for d in decisions:
                d["outcome"] = reason
        else:
            agent.log("proposal", dict(step=step, tool=tool))
            try:
                if answer["name"] != tool:
                    raise ValueError("Unexpected focus tool")
                edits = Updates.model_validate(answer["arguments"]).edits
                ids = {edit.target for edit in edits}
                if len(ids) != len(edits) or not ids.issubset(range(1, len(items) + 1)):
                    raise ValueError("Invalid targets")
            except (KeyError, TypeError, ValueError):
                skipped(agent, step, UnusableToolOutput())
                for d in decisions:
                    d["outcome"] = "rejected"
            else:
                # A verified removal always has the last word in this round.
                for edit in sorted(edits, key=lambda e: items[e.target - 1]["action"] == "remove"):
                    agent.check()
                    d = decisions[edit.target - 1]
                    try:
                        previous = len(plan.exclusions)
                        plan, draft = _apply(
                            plan,
                            draft,
                            paint,
                            d,
                            edit,
                            validate,
                            strict=agent.guard == "reconstruct",
                        )
                        if len(plan.exclusions) < previous:
                            d["reconsidered"] = True
                    except ValueError:
                        d["outcome"] = "rejected"
                    else:
                        d["outcome"] = "accepted"
            if any(d["outcome"] == "rejected" for d in decisions):
                agent.log("tool_rejected", dict(step=step, category="focus"))
            else:
                agent.log(
                    "tool_valid",
                    dict(step=step, tool=tool, input_sha256=fingerprint(answer["arguments"])),
                )
    agent.log("focus", dict(seconds=round(time.monotonic() - start, 4), items=decisions))
    alerts = [
        alert("uncertain", f"Check local {d['action']} review ({d['outcome']}).", d["box"])
        for d in decisions
        if d["outcome"] != "declined"
    ]
    return plan, alerts
