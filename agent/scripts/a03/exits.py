"""Hold long, unsupported projections from short tips for human review.

A supported sheet cut may continue through blank paper. Historical audits use the original
length ratios. Raw tool arguments retain the proposal. Thresholds are heuristics.
"""

from math import dist

import cv2
import numpy as np

from streetops.contracts import Issue, Plan
from streetops.junctions import cross, ink_support
from streetops.render import padded_box

from .margins import _clear, _flanked, _frame


def _mouth(road, exit_, size, *, isolated=False, evidence_first=False):
    """Find a simple projected cap, with a printed segment behind each tip."""
    points = road.polygon
    n = len(points)
    ends = exit_.endpoints
    if not ends or exit_.side not in ("north", "south", "west", "east") or n < 6:
        return None
    axis = 0 if exit_.side in ("west", "east") else 1
    edge = 0 if exit_.side in ("north", "west") else size[axis]
    if any(abs(p[axis] - edge) > 0.1 * size[axis] or points.count(p) != 1 for p in ends):
        return None
    i, j = (points.index(p) for p in ends)
    if (i - j) % n == 1:
        i, j = j, i
    if (j - i) % n != 1:
        return None  # Bent frame. Do not infer a straight cap.
    if any(
        other.id != exit_.id and any(p in ends for p in (other.endpoints or []))
        for other in road.exits
    ):
        return None
    fixed = set(road.fixed_edges)
    before, after = (i - 1) % n, (j + 1) % n
    if not {before, i, j} <= fixed or {(before - 1) % n, after} & fixed:
        return None
    a, b, c, d, e, f = [points[k % n] for k in range(i - 2, i + 4)]
    span = dist(c, d)
    # A lone exit has no other independently drawn mouth on this side
    # corroborating its projection. Still require *both* extensions to
    # exceed the cap width and both short, printed approaches.
    widths, ratio = (1, 1.5) if isolated else (3, 2)
    if evidence_first:
        # A long approach is not evidence in the blank area beyond its tip.
        # Leave small cap offsets within the local tracing uncertainty alone.
        if min(dist(b, c), dist(d, e)) <= max(15, 2 * road.radius):
            return None
    elif dist(b, c) <= max(widths * span, ratio * dist(a, b)) or dist(d, e) <= max(
        widths * span, ratio * dist(e, f)
    ):
        return None
    if b == e or points.count(b) != 1 or points.count(e) != 1:
        return None
    quad = np.array([b, c, d, e], np.float64)
    v = np.roll(quad, -1, axis=0) - quad
    turns = [cross(v[k - 1], v[k]) for k in range(4)]
    if not (min(turns) > 0 or max(turns) < 0):
        return None
    # The chord must split the two held vertices cleanly from the retained
    # ring. This also excludes loops and cuts through a surrounding junction.
    line = quad[3] - quad[0]
    side = cross(line, quad[1] - quad[0])
    if any(
        side * cross(line, np.asarray(pt) - quad[0]) >= 0
        for idx, pt in enumerate(points)
        if idx not in (before, i, j, after)
    ):
        return None
    return i, j, np.asarray([a, b, c, d, e, f], dtype=np.float64)


def _blank(gray, points, radius):
    """Expect ink on both approaches, very little on the extension or its interior."""
    a, b, c, d, e, f = points
    radius = max(3, min(12, radius))
    dark = 145
    if min(ink_support(gray, a, b, radius, dark), ink_support(gray, e, f, radius, dark)) < 0.5:
        return False
    if max(ink_support(gray, b, c, radius, dark), ink_support(gray, d, e, radius, dark)) > 0.05:
        return False
    t = np.linspace(0.1, 0.9, 48)[:, None]
    left, right = b + (c - b) * t, e + (d - e) * t
    xy = np.rint(left[:, None, :] + (right - left)[:, None, :] * t).astype(int)
    x = np.clip(xy[:, :, 0], 0, gray.shape[1] - 1)
    y = np.clip(xy[:, :, 1], 0, gray.shape[0] - 1)
    sample = gray[y, x]
    return bool(np.mean(sample < dark) < 0.01 and np.std(sample) < 15)


def _sheet_edge(view, positions, offsets, depth):
    """A tilted frame need not produce a step at the same column on every row."""
    limit = int(min(view.shape[1] * 0.1, depth))
    if limit >= 12 and max(positions) < view.shape[0]:
        rows = np.linspace(*positions, 65).astype(int)
        samples = view[rows, :limit].astype(np.float32)
        step = samples[:, 6:] - samples[:, :-6]
        expected = np.linspace(*offsets, 65)
        near = np.abs(np.arange(3, limit - 3) - expected[:, None]) <= 10
        if (np.where(near, step, 0).max(axis=1) >= 12).mean() >= 0.80:
            return True
    return False


def _supported_exit(gray, points, side, road, plan, *, brackets=False, anchors=None):
    """Verify a proposed corridor against its ink, an unobstructed gap and a local sheet cut."""
    a, b, c, d, e, f = points
    legs = np.array([b - a, e - f])
    runs = np.array([c - b, d - e])
    lengths = np.linalg.norm(legs, axis=1)
    gaps = np.linalg.norm(runs, axis=1)
    if min(lengths) < 20 or min(gaps) <= 0:
        return False
    direction = legs / lengths[:, None]
    outgoing = runs / gaps[:, None]
    if direction[0] @ direction[1] < 0.94 or np.min((direction * outgoing).sum(axis=1)) < 0.96:
        return False
    along = direction.mean(axis=0)
    width = abs(cross(along, e - b))
    extent = abs(cross(along, d - c))
    if width < 20 or not 0.74 * width <= extent <= 1.26 * width:
        return False
    # At a corner the opposite bank may only have a short solid return.
    # Only the longer approach can support a gap of that size.
    short_return = max(gaps) <= 1.6 * width and max(lengths) >= width
    if anchors is not None and min(lengths) >= 0.1 * width and max(lengths) >= 1.5 * width:
        short_return |= max(gaps) <= 2 * width
    if max(gaps) > 5 * width or (not short_return and np.any(gaps > 3 * lengths)):
        return False
    axis = 0 if side in ("west", "east") else 1
    positive = side in ("east", "south")
    if np.min(outgoing[:, axis] * (1 if positive else -1)) < 0.28:
        return False
    view = gray if axis == 0 else gray.T
    if positive:
        view = view[:, ::-1]
    border = view.shape[1] - 1 if positive else 0
    depth = min(abs(b[axis] - border), abs(e[axis] - border))
    off = np.abs(points[2:4, axis] - border)
    frame = _frame(view, c[1 - axis], d[1 - axis], depth)
    flanked = brackets or _flanked(plan.roads, road.id, side, axis, points[2:4], width)
    if max(gaps) > 2.5 * width and not flanked:
        return False
    near_edge = _sheet_edge(view, points[2:4, 1 - axis], off, depth)
    if not near_edge:
        if frame is None:
            # A very short continuation clipped exactly at a full-bleed scan
            # is allowed. A longer one needs independently flanking mouths.
            if max(off) > 3 or (not flanked and max(gaps) > 0.8 * width):
                return False
        else:
            # A proposal may conservatively stop at the inner fold. Do not
            # accept the same discrepancy beyond the sheet into the binding.
            if min(off) < frame - 12 or max(off) > frame + min(64, max(20, 0.23 * width)):
                return False
    radius = min(12, max(3, road.radius))
    p, q, r, s = (a, b, e, f) if anchors is None else anchors
    if min(ink_support(gray, p, q, radius, 145), ink_support(gray, r, s, radius, 145)) < 0.75:
        return False
    if ink_support(gray, b, e, 3, 145) > 0.35:
        return False  # A transverse line across the mouth can mark a stop.
    quad = np.int32(np.clip(points[1:5], 0, np.array(gray.shape[::-1]) - 1))
    others = [r for r in plan.roads if r.id != road.id] + plan.exclusions
    return cv2.isContourConvex(quad) and _clear(gray, quad, others, local_paper=True)


def review_extensions(
    image, plan: Plan, *, check_isolated=False, evidence_first=False, context=False
) -> tuple[Plan, int]:
    """Read only validated input. Keep the original plan intact for auditing."""
    out = plan.model_copy(deep=True)
    gray = None
    held = 0
    used = {item.id for item in [*out.unresolved, *out.dismissed]}
    # Decide support from the original plan so iteration order cannot
    # make an exit isolated as a consequence of an earlier hold.
    sides = {}
    if check_isolated:
        for r in plan.roads:
            for e in r.exits:
                if e.endpoints and all(pt in r.polygon for pt in e.endpoints):
                    sides.setdefault(e.side, set()).add(r.id)
    for road in out.roads:
        for exit_ in list(road.exits):
            isolated = check_isolated and sides.get(exit_.side) == {road.id}
            found = _mouth(
                road, exit_, image.size, isolated=isolated, evidence_first=evidence_first
            )
            if found is None or len(out.unresolved) + len(out.dismissed) >= 200:
                continue
            if gray is None:
                gray = np.asarray(image.convert("L"))
            i, j, points = found
            ring = road.polygon
            tagged = road.inferences()
            marked = any(tagged.get(k) == "frame" for k in ((i - 1) % len(ring), j))
            blank = _blank(gray, points, road.radius)
            if not blank and not (context and marked):
                continue
            if context and _supported_exit(gray, points, exit_.side, road, plan):
                # Preserve the two measured starts and fixed side extensions.
                # A frame prediction never moves either printed approach.
                for k in ((i - 1) % len(ring), j):
                    road._inferred[road.edge(k)] = "frame"
                continue
            if not blank:
                # A tag alone cannot authorize crossing a barrier. Leave real
                # returning bank ink for manual inspection instead of trimming it.
                _, b, c, d, e, _ = points
                radius = min(12, max(3, road.radius))
                if (
                    max(ink_support(gray, b, c, radius, 145), ink_support(gray, d, e, radius, 145))
                    > 0.30
                ):
                    continue
            keep = [idx for idx in range(len(ring)) if idx not in (i, j)]
            # Keep the fixed edge at the last supported tip. It now joins the
            # opposite tip across the mouth instead of an inferred extension.
            road.polygon = [ring[idx] for idx in keep]
            road.fixed_edges = [k for k, idx in enumerate(keep) if idx in road.fixed_edges]
            road.exits.remove(exit_)
            reason = (
                "Held a projection beyond the last printed bank tips."
                if evidence_first
                else f"Held a blank projection beyond short printed banks. Isolated side: {isolated}."
            )
            info = (
                f"Verify {road.id} toward {exit_.side}. {reason} "
                f"Proposed endpoints {exit_.endpoints}. "
                f"Source claim: {exit_.evidence}"
            )
            ident = next(f"projection-{n}" for n in range(201) if f"projection-{n}" not in used)
            used.add(ident)
            out.unresolved.append(
                Issue(
                    id=ident,
                    evidence=info[:2400],
                    box=padded_box(points[1:5].astype(int).tolist(), image.size),
                )
            )
            road.continuation = (
                f"Held {exit_.side} projection for review. Original claim: {road.continuation}"[
                    :2400
                ]
            )
            held += 1
    return out, held
