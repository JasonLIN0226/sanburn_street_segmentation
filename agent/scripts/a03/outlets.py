"""Provisional outlets across a verified blank margin. Retain every observed tip."""

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from streetops.junctions import cross

from .exits import _supported_exit
from .margins import _frame


@dataclass
class Mouth:
    road: str
    index: int
    side: str
    ends: list
    offset: int
    width: float
    reach: float
    independent: bool
    quad: np.ndarray


def _approach(road, index, step, tagged):
    """Walk back over a short, aligned break to find the actual printed anchor."""
    size = len(road.polygon)
    fixed = set(road.fixed_edges)
    direction = None
    for _ in range(4):
        j = (index + step) % size
        edge = j if step == -1 else index
        a, b = np.array(road.polygon[j]), np.array(road.polygon[index])
        tangent = (b - a) / dist(a, b)
        if direction is None:
            direction = tangent
        if tangent @ direction < 0.985:
            return None
        if edge not in fixed:
            return a, b
        if tagged.get(edge) not in ("junction", "width"):
            return None
        index = j
    return None


def candidate(gray, plan, road, i):
    """Require independent ink, a measurable cut and room for the full corridor."""
    n = len(road.polygon)
    j = (i + 1) % n
    tagged = road.inferences()
    if i in tagged or road.radius == 0:
        return None
    tips = np.float64([road.polygon[i], road.polygon[j]])
    if any(
        p in [road.polygon[i], road.polygon[j]] for e in road.exits for p in (e.endpoints or [])
    ):
        return None
    for issue in plan.unresolved:
        if issue.box and issue.id.startswith(
            ("projection-", "paired-end-", "staggered-", "bank-alignment-")
        ):
            x, y, u, v = issue.box
            if any(x <= p[0] < u and y <= p[1] < v for p in tips):
                return None
    left = _approach(road, i, -1, tagged)
    right = _approach(road, j, 1, tagged)
    if left is None or right is None:
        return None
    a, b = left
    f, e = right
    legs = tips - np.array([a, f])
    runs = np.linalg.norm(legs, axis=1)
    if min(runs) < 20:
        return None
    directions = legs / runs[:, None]
    if directions[0] @ directions[1] < 0.99:
        return None
    tangent = directions.mean(axis=0)
    width = abs(cross(tangent, tips[1] - tips[0]))
    if width < max(24, 0.6 * dist(*tips)):
        return None
    size = np.array(gray.shape[::-1])
    border = np.where(directions < 0, 0, size - 1)
    reach = np.divide(
        border - tips, directions, out=np.full_like(tips, np.inf), where=directions != 0
    )
    axis = int(np.argmin(reach[0]))
    if axis != np.argmin(reach[1]) or np.prod(directions[:, axis]) <= 0:
        return None
    if min(reach[:, axis]) < 0.1 * width or max(reach[:, axis]) > 6 * width:
        return None
    # Near-tangential approaches can run along the frame. A small change
    # of heading would move an inferred contact a long way along the cut.
    if min(abs(directions[:, axis])) < 0.55:
        return None
    positive = directions[0, axis] > 0
    side = (("west", "east"), ("north", "south"))[axis][int(positive)]
    view = gray if axis == 0 else gray.T
    if positive:
        view = view[:, ::-1]
    rough = tips + directions * reach[:, axis, None]
    depth = np.abs(tips[:, axis] - border[:, axis])
    frame = _frame(view, *rough[:, 1 - axis], min(depth))
    if frame is None:
        return None
    gap = (depth - frame) / np.abs(directions[:, axis])
    ends = np.rint(tips + directions * gap[:, None]).astype(int)
    if min(gap) < 0.1 * width or np.any(ends < 0) or np.any(ends >= size):
        return None
    extent = abs(cross(tangent, ends[1] - ends[0]))
    if not 0.75 * width <= extent <= 1.25 * width:
        return None
    extra = np.linalg.norm(tips - np.array([b, e]), axis=1)
    longest = max(gap + extra) / width
    if longest > 5 or max(extra) > 2.5 * width:
        return None
    # The last step of an already inferred junction cannot vouch for its own direction.
    points = np.array([a, tips[0], *ends, tips[1], f])
    if not _supported_exit(gray, points, side, road, plan, brackets=True, anchors=(a, b, e, f)):
        return None
    return Mouth(
        road.id,
        i,
        side,
        ends.tolist(),
        frame,
        width,
        longest,
        max(extra) == 0 and longest <= 2.5,
        np.float32(points[1:5]),
    )


def supported(mouth, other_mouths, roads):
    """Use the original candidates only. A long break must be bracketed on both sides."""
    axis = 0 if mouth.side in ("west", "east") else 1
    axis_along = 1 - axis
    low, high = sorted(p[axis_along] for p in mouth.ends)
    first = set()
    last = set()

    def witness(name, ends):
        if name == mouth.road or not ends:
            return
        other = sorted(p[axis_along] for p in ends)
        if other[1] < low:
            first.add(name)
        if other[0] > high:
            last.add(name)

    for other in other_mouths:
        if (
            other.independent
            and other.side == mouth.side
            and abs(other.offset - mouth.offset) < 0.25 * mouth.width
        ):
            witness(other.road, other.ends)
    for road in roads:
        for e in road.exits:
            if (
                e.side == mouth.side
                and e.endpoints
                and all(
                    p in road.polygon and abs(p[axis] - mouth.ends[0][axis]) < 0.25 * mouth.width
                    for p in e.endpoints
                )
            ):
                witness(road.id, e.endpoints)
    if not mouth.independent:
        return bool(first and last and len(first | last) >= 2)
    return bool(first or last)


def separated(items):
    """Abstain on both conflicting exits, regardless of polygon order."""
    bad = set()
    for i, first in enumerate(items):
        for j in range(i):
            area, _ = cv2.intersectConvexConvex(first.quad, items[j].quad)
            if area > 0:
                bad.update((i, j))
    return [item for i, item in enumerate(items) if i not in bad]
