"""Finish validated large-sheet geometry with the original scan and the current draft only."""

from __future__ import annotations

import cv2
import numpy as np

from streetops.contracts import Exit, Issue, check_plan, inventory_plan
from streetops.render import padded_box

from .alignment import _simple_change
from .outlets import candidate, separated, supported
from .returns import collapsed, recover


def _splice(road, index, points, tags, exclusions):
    """Insert a path between consecutive vertices. Leave all the other directed edges alone."""
    old = road.polygon
    if len(old) + len(points) > 384 or len(tags) != len(points) + 1:
        return None
    segment = [old[index], *points, old[(index + 1) % len(old)]]
    if len({tuple(p) for p in segment}) != len(segment):
        return None
    ring = old[: index + 1] + points + old[index + 1 :]
    src = np.int32(old)
    dst = np.int32(ring)
    if cv2.contourArea(dst) <= cv2.contourArea(src) or not _simple_change(
        src, dst, range(index, index + len(tags))
    ):
        return None
    # A replacement must not cross a courtyard or a previously excluded parcel.
    quad = np.int32(segment)
    x, y, w, h = cv2.boundingRect(quad)
    if w * h > 8_000_000:
        return None
    if exclusions:
        area = np.zeros((h, w), np.uint8)
        denied = np.zeros_like(area)
        cv2.fillPoly(area, [quad], 1, offset=(-x, -y))
        for exclusion in exclusions:
            cv2.fillPoly(denied, [np.int32(exclusion.polygon)], 1, offset=(-x, -y))
        if np.any(area & denied):
            return None
    new = road.model_copy(deep=True)
    new.polygon = ring
    new.fixed_edges = sorted(
        [j if j < index else j + len(points) for j in road.fixed_edges if j != index]
        + [index + i for i, t in enumerate(tags) if t]
    )
    new._inferred.pop(road.edge(index), None)
    for i, t in enumerate(tags):
        if t and t != "cap":
            new._inferred[new.edge(index + i)] = t
    return new


def _unused(prefix, items):
    used = {q.id for q in items}
    return next(f"{prefix}-{i}" for i in range(len(used) + 1) if f"{prefix}-{i}" not in used)


def finish_context(image, inventory, check=lambda: None):
    """Use a frozen candidate set. One proposed extension cannot create evidence for another."""
    counts = {"banks": 0, "outlets": 0, "held": 0}
    plan, notes = inventory_plan(inventory)
    check_plan(plan, notes, image.size)
    if not any(r.inferences() for r in plan.roads):
        return inventory, counts
    # Corrections are published for inspection only once. Do not let an
    # already reviewed extension validate a new, longer projection.
    if any(z.id.startswith("context-check-") for z in plan.unresolved):
        return inventory, counts
    gray = np.asarray(image.convert("L"))
    out = plan.model_copy(deep=True)
    mouths = []
    for r in plan.roads:
        check()
        for i in r.fixed_edges:
            edge = candidate(gray, plan, r, i)
            if edge:
                mouths.append(edge)
    mouths = separated(mouths)
    eligible = {
        (edge.road, edge.index): edge for edge in mouths if supported(edge, mouths, plan.roads)
    }
    for pos, road in enumerate(plan.roads):
        check()
        tagged = road.inferences()
        for i in sorted(road.fixed_edges, reverse=True):
            if len(out.unresolved) >= 200:
                break
            current = out.roads[pos]
            edge = eligible.get((road.id, i))
            patch = None
            tips = [road.polygon[i], road.polygon[(i + 1) % len(road.polygon)]]
            if edge:
                if len(current.exits) >= 48:
                    continue
                desc = f"Provisional {edge.side} outlet from {tips} to {edge.ends}. Check both printed approaches, the clear margin and the paper edge."
                patch = (edge.ends, ["frame", "cap", "frame"])
            elif tagged.get(i) == "junction" and collapsed(road, i, image.size):
                patch = recover(gray, plan, road, i)
                if patch:
                    desc = f"Restored a bank at {tips} between adjacent street corners. Inspect the printed line and any inferred width."
            else:
                continue
            new = None
            if patch:
                points, tags = patch
                new = _splice(current, i, points, tags, plan.exclusions)
            if new is not None and edge:
                new.exits.append(
                    Exit(
                        id=_unused("cut", new.exits),
                        side=edge.side,
                        endpoints=edge.ends,
                        evidence=desc,
                    )
                )
                new.continuation = (desc + " Original draft. " + new.continuation)[:2400]
            if new is None and edge:
                continue
            if new is None:
                desc = f"Check a long closing edge at {tips}. A bank may be missing."
            area = padded_box(tips + (patch[0] if patch else []), image.size)
            out.unresolved.append(
                Issue(
                    id=_unused("context-check", out.unresolved),
                    evidence=f"Review {road.id}. " + desc,
                    box=area,
                )
            )
            if new is not None:
                out.roads[pos] = new
            try:
                check_plan(out, notes, image.size)
            except ValueError:
                out.roads[pos] = current
                out.unresolved.pop()
                continue
            if new is None:
                counts["held"] += 1
            elif edge:
                counts["outlets"] += 1
            else:
                counts["banks"] += 1
    return check_plan(out, notes, image.size), counts
