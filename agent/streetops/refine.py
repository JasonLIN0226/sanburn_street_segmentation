"""Bounded second look at suspect geometry. The only visual input is the source scan."""

from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from .contracts import Model, Text, function_tool
from .masks import fingerprint
from .provider import UnusableToolOutput, pixels, text
from .render import alert, padded_box
from .sketch import SKETCH_DESCRIPTION, InferredStart, Sketch, SketchRoad
from .store import Limit


class Redraw(Model):
    observation: Text
    replacement: SketchRoad[InferredStart] | None


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def fault(vertices):
    """Find a retraced path or strict interior crossing in a single normalized ring."""
    p = [tuple(v) for v in vertices]
    if len(set(p)) < len(p):
        if any(v == p[i - 2] for i, v in enumerate(p)):
            return "fold"
        return "repeat"
    edges = zip(p, p[1:] + p[:1], strict=True)
    if any(
        _turn(a, b, c) * _turn(a, b, d) < 0 and _turn(c, d, a) * _turn(c, d, b) < 0
        for (a, b), (c, d) in combinations(edges, 2)
    ):
        return "crossing"
    return None


def _window(road, size, kind):
    # A folded trace may have stopped before reaching the far end. Extend along
    # its major axis for a second look, never infer an endpoint from this box.
    box = list(padded_box(road.polygon, size, 384))
    if kind == "fold":
        axis = int(box[3] - box[1] > box[2] - box[0])
        box[axis], box[axis + 2] = 0, size[axis]
        box[1 - axis] = max(0, box[1 - axis] - 640)
        box[3 - axis] = min(size[1 - axis], box[3 - axis] + 640)
    return box


def _views(image, box):
    """The first view supplies context. Two half-size strips keep long banks legible."""
    x, y, u, v = box
    width, height = u - x, v - y
    views = [box]
    if max(width, height) > 3400 and max(width, height) > 1.8 * min(width, height):
        if height > width:
            views = [[x, y, u, (y + v) // 2 + 160], [x, (y + v) // 2 - 160, u, v]]
        else:
            views = [[x, y, (x + u) // 2 + 160, v], [(x + u) // 2 - 160, y, u, v]]
    for view in views:
        im = image.crop(view)
        im.thumbnail((2080, 2080), Image.Resampling.LANCZOS)
        yield from pixels(im, dict(box=view, display_wh=list(im.size)))


def _overlap(old, new, box, kind):
    """Compare footprints at bounded resolution. Never replace a different street."""
    x, y, u, v = box
    if any(not (x <= a <= u and y <= b <= v) for a, b in new.polygon):
        return False
    step = max(1, (max(u - x, v - y) + 2047) // 2048)

    def grid(r):
        a = np.zeros(((v - y) // step + 1, (u - x) // step + 1), np.uint8)
        poly = ((np.asarray(r.polygon) - [x, y]) // step).astype(np.int32)
        return cv2.fillPoly(a, [poly], 1)

    a, b = grid(old), grid(new)
    initial, edited, shared = int(a.sum()), int(b.sum()), int((a & b).sum())
    if not min(initial, edited) or shared < 0.55 * min(initial, edited):
        return False
    if kind == "fold":
        return initial * 0.5 <= edited <= initial * 16
    return initial * 0.4 <= edited <= initial * 1.75


def _replace(plan, index, proposal, kind, box):
    old = plan.roads[index]
    if proposal.id != old.id or proposal.name != old.name:
        raise ValueError("Wrong target")
    new = (
        Sketch[InferredStart](
            roads=[proposal], exclusions=[], aliases=[], dismissed=[], unresolved=[]
        )
        .to_plan()
        .roads[0]
    )
    if new.radius > max(12, old.radius) or fault(new.polygon) or not _overlap(old, new, box, kind):
        raise ValueError("Unsafe replacement")
    changed = plan.model_copy(deep=True)
    changed.roads[index] = new
    return changed


def guard(agent, plan, validate, guide):
    """Apply at most two single-road proposals before rendering. Failed checks become alerts."""
    scan = agent.source
    suspects = []
    for index, road in enumerate(plan.roads):
        agent.check()
        if problem := fault(road.polygon):
            suspects.append((index, problem))
    suspects.sort(key=lambda pair: pair[1] != "fold")
    agent.log("geometry_check", dict(checked=len(plan.roads), flagged=len(suspects)))
    alerts = []
    for rank, (index, kind) in enumerate(suspects):
        road = plan.roads[index]
        box = _window(road, scan.size, kind)
        outcome = "limit"
        if rank < 2:
            agent.check()
            target = dict(
                native_wh=list(scan.size),
                target_id=road.id,
                target_name=road.name,
                issue=kind,
                visible_box=box,
                prior_outline=road.polygon,
            )
            step = f"redraw.{rank}.0"
            tools = [function_tool("redraw_street", Redraw, SKETCH_DESCRIPTION)]
            content = [text(target), *_views(scan, box)]
            try:
                reply = agent.gateway.call(step, guide, content, tools, 3584)
            except UnusableToolOutput:
                # Only a known, settled cost can fall back. Uncertain charges,
                # cancellations and lease errors must propagate to the worker.
                outcome = "invalid"
            except Limit:
                outcome = "budget"
            else:
                tool = "redraw_street"
                agent.log("proposal", dict(step=step, tool=tool))
                try:
                    if reply["name"] != tool:
                        raise ValueError("Unexpected redraw tool")
                    patch = Redraw.model_validate(reply["arguments"])
                    if patch.replacement is not None:
                        revised = _replace(plan, index, patch.replacement, kind, box)
                        validate(revised)
                        plan = revised
                        outcome = "accepted"
                    else:
                        outcome = "declined"
                except ValueError:
                    agent.log("tool_rejected", dict(step=step, category="redraw"))
                    outcome = "rejected"
                else:
                    agent.log(
                        "tool_valid",
                        dict(step=step, tool=tool, input_sha256=fingerprint(reply["arguments"])),
                    )
        agent.log("geometry_decision", dict(index=index, issue=kind, box=box, outcome=outcome))
        note = (
            "Check the proposed redraw."
            if outcome == "accepted"
            else "Original retained. Inspect this outline before sign-off."
        )
        alerts.append(alert("uncertain", f"Boundary {kind}. {note}", box, label=road.id))
    return plan, alerts
