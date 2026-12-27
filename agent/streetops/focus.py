"""Use the draft to find unanswered locations in the survey and conflicts with scan ink."""

import re
import time

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .contracts import Exclusion, Model, function_tool
from .masks import fingerprint
from .provider import UnusableToolOutput, pixels, text
from .render import _simple_change, alert
from .self_review import _severs
from .sketch import ATLAS_DESCRIPTION, Course, InferredStart, Sketch
from .store import Limit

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


def targets(image, plan, survey):
    """Select at most three localized checks, including at most one paint conflict."""
    w, h = image.size
    draft = np.zeros(((h + STEP - 1) // STEP, (w + STEP - 1) // STEP), np.uint8)
    for r in plan.roads:
        _fill(draft, r.polygon, 1)
    for e in plan.exclusions:
        _fill(draft, e.polygon, 0)
    if not draft.any() or min(w, h) < 256:
        return draft, None, []
    paint = _paint(image, draft)
    risks = sorted(_intrusions(draft, paint), reverse=True)[:1]
    risks.extend(sorted(_leads(draft, paint, survey), reverse=True))
    selected = []
    for _, action, (x, y) in risks:
        if any(
            q["action"] == action and (q["at"][0] - x) ** 2 + (q["at"][1] - y) ** 2 < 480**2
            for q in selected
        ):
            continue
        size = 2560
        left = max(0, min(x - size // 2, w - size))
        top = max(0, min(y - size // 2, h - size))
        box = [left, top, min(w, left + size), min(h, top + size)]
        selected.append(dict(target=len(selected) + 1, action=action, at=[x, y], box=box))
        if len(selected) == 3:
            break
    return draft, paint, selected


def _inputs(image, draft, items):
    yield text(dict(native_wh=list(image.size), targets=items))
    for item in items:
        a, b, c, d = item["box"]
        source = image.crop(item["box"])
        source.thumbnail((1560, 1560), Image.Resampling.LANCZOS)
        hint = source.copy()
        hint.thumbnail((700, 700))
        region = Image.fromarray(
            draft[b // STEP : (d + STEP - 1) // STEP, a // STEP : (c + STEP - 1) // STEP] * 110
        )
        shade = region.resize(hint.size, Image.Resampling.NEAREST)
        hint.paste((16, 110, 255), mask=shade)
        for kind, im in (("scan", source), ("approximate draft", hint)):
            yield from pixels(
                im,
                dict(target=item["target"], view=kind, box=item["box"], display_wh=list(im.size)),
            )


def _apply(plan, draft, paint, item, edit, validate):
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
        for e in plan.exclusions:
            _fill(region, e.polygon, 0)
        if (change & (1 - region)).any():
            raise ValueError("Conflicts with an exclusion")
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
        revised.exclusions.append(Exclusion(polygon=road.polygon, radius=0, evidence=edit.evidence))
    validate(revised)
    return revised, draft ^ change


def focus(agent, plan, survey, validate, guide):
    """One optional call on disagreements only. Keep the validated draft on abstention."""
    start = time.monotonic()
    agent.check()
    draft, paint, items = targets(agent.source, plan, survey)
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
                step, guide, list(_inputs(agent.source, draft, items)), tools, 3584
            )
        except (UnusableToolOutput, Limit) as exc:
            for d in decisions:
                d["outcome"] = "budget" if isinstance(exc, Limit) else "invalid"
        else:
            agent.log("proposal", dict(step=step, tool=tool))
            try:
                if answer["name"] != tool:
                    raise ValueError("Unexpected focus tool")
                edits = Updates.model_validate(answer["arguments"]).edits
                ids = {edit.target for edit in edits}
                if len(ids) != len(edits) or not ids.issubset(range(1, len(items) + 1)):
                    raise ValueError("Invalid targets")
            except ValueError:
                for d in decisions:
                    d["outcome"] = "rejected"
            else:
                for edit in edits:
                    agent.check()
                    d = decisions[edit.target - 1]
                    try:
                        plan, draft = _apply(plan, draft, paint, d, edit, validate)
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
