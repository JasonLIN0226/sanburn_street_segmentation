"""Test an uncertain mouth against the source before proposing a provisional exit.

A suspected opening is required in the submitted plan. Neither the name of
the map nor any words from the reviewer's notes participate in this decision.
"""

import math

import cv2
import numpy as np

from streetops.contracts import Exit, Plan
from streetops.junctions import cross, ink_support
from streetops.render import padded_box


def _frame(view, start, end, depth):
    """Read the paper edge from a lightness step shared across the opening."""
    m, n = view.shape
    low, high = sorted((start, end))
    if not 0 <= low < high <= m - 1:
        return None
    # Limit the search to the outer margin before the bank tips.
    limit = int(min(n * 0.1, depth))
    if limit < 12:
        return None
    samples = view[np.linspace(low, high, 65).astype(int), :limit].astype(np.float32)
    step = samples[:, 6:] - samples[:, :-6]
    med = np.median(step, axis=0)
    i = int(med.argmax())
    if med[i] < 10 or np.mean(step[:, i] >= 5) < 0.65:
        return None
    return i + 3


def _flanked(roads, road_id, side, axis, endpoints, width):
    """A long projection needs separate, already drawn exits on both flanks."""
    along = endpoints[:, 1 - axis]
    left, right = set(), set()
    for road in roads:
        if road.id == road_id:
            continue
        for item in road.exits:
            pts = item.endpoints
            if item.side != side or not pts or any(p not in road.polygon for p in pts):
                continue
            if any(abs(p[axis] - endpoints[0, axis]) > width / 4 for p in pts):
                continue
            if max(p[1 - axis] for p in pts) < min(along):
                left.add(road.id)
            if min(p[1 - axis] for p in pts) > max(along):
                right.add(road.id)
    return bool(left and right and len(left | right) >= 2)


def _rays(gray, banks, road, others):
    a, b, c, d = banks
    tips = banks[1:3]
    legs = tips - banks[[0, 3]]
    support = np.linalg.norm(legs, axis=1)
    directions = legs / support[:, None]
    if directions[0] @ directions[1] < math.cos(math.radians(5)):
        return None
    tangent = directions.mean(axis=0)
    width = abs(cross(tangent, c - b))
    if width < max(12, 0.6 * math.dist(b, c)) or min(support) < width:
        return None
    size = np.array(gray.shape[::-1])
    border = np.where(directions < 0, 0, size - 1)
    distance = np.divide(
        border - tips, directions, out=np.full_like(tips, np.inf), where=directions != 0
    )
    axes = distance.argmin(axis=1)
    axis = axes[0]
    if axis != axes[1] or np.prod(directions[:, axis]) <= 0:
        return None
    ray = distance[:, axis]
    if min(ray) <= 0 or np.any(ray > 4 * support):
        return None
    rough = tips + directions * ray[:, None]
    positive = directions[0, axis] > 0
    side = (("west", "east"), ("north", "south"))[axis][int(positive)]
    view = gray if axis == 0 else gray.T
    if positive:
        view = view[:, ::-1]
    depth = np.abs(tips[:, axis] - border[:, axis])
    frame = _frame(view, *rough[:, 1 - axis], min(depth))
    if frame is None:
        return None
    gap = (depth - frame) / np.abs(directions[:, axis])
    endpoints = np.rint(tips + directions * gap[:, None]).astype(int)
    if np.any(endpoints < 0) or np.any(endpoints >= size) or min(gap) < 0.1 * width:
        return None
    if np.any(gap > 3 * support):
        return None
    if np.any(gap > support) or max(gap) > 2 * width:
        if min(support) < 1.5 * width or not _flanked(
            others, road.id, side, axis, endpoints, width
        ):
            return None
    final_width = cross(tangent, endpoints[1] - endpoints[0])
    if not 0.75 <= final_width / cross(tangent, c - b) <= 1.25:
        return None
    radius = max(3, min(12, road.radius))
    if min(ink_support(gray, a, b, radius, 145), ink_support(gray, c, d, radius, 145)) < 0.8:
        return None
    if ink_support(gray, b, c, radius, 145) > 0.1:
        return None
    return side, endpoints


def _clear(gray, quad, others, *, inspect_cap=False, local_paper=False):
    """Exclude any mapped overlap or substantial print across the open margin."""
    # Reject contact with a different street or exclusion in the projected area.
    # Inset the interior ink test to avoid the tip strokes and the frame.
    q = quad.astype(np.float64)
    q += 0.12 * (q[[1, 0, 3, 2]] - q)
    if inspect_cap:
        # A short inward correction must also check the model's proposed end
        # for a transverse barrier, even when it misses both bank lines.
        q[1:3] = quad[1:3]
    q += 0.06 * (q[[3, 2, 1, 0]] - q)
    q = np.rint(q).astype(np.int32)
    x, y, w, h = cv2.boundingRect(q)
    if w * h > 8_000_000 or min(w, h) < 4:
        return False
    patch = gray[y : y + h, x : x + w]
    offset = np.int32([x, y])
    roi = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(roi, q - offset, 1)
    pixels = patch[roi != 0]
    if pixels.size == 0 or np.std(pixels) > 15:
        return False
    # Dark paper near a binding can put many background pixels below an
    # absolute cutoff. Check contrast to that paper as well as thin barriers.
    cutoff = min(145, float(np.median(pixels)) - 30) if local_paper else 145
    if np.mean(pixels < cutoff) > 0.01:
        return False
    # A thin transverse fence or line can cover very little total area.
    ink = np.uint8(patch < min(145, float(np.median(pixels)) - 30)) & roi
    if ink.any():
        stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:]
        if len(stats) and int(stats[:, 2:4].max()) >= 0.25 * math.dist(quad[0], quad[3]):
            return False
    x, y, w, h = cv2.boundingRect(quad)
    if w * h > 8_000_000:
        return False
    offset = np.int32([x, y])
    roi = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(roi, quad - offset, 1)
    cover = np.zeros((h, w), np.uint8)
    for other in others:
        cv2.fillPoly(cover, [np.int32(other.polygon) - offset], 1)
    # Permit contact at the existing mouth but not beyond it.
    cv2.line(roi, quad[0] - offset, quad[3] - offset, 0, 3)
    return not np.any(roi & cover)


def _candidate(gray, plan, road, idx, issues, anchors):
    pts = road.polygon
    n = len(pts)
    j = (idx + 1) % n
    b, c = pts[idx], pts[j]
    if any(b in (exit_.endpoints or []) or c in (exit_.endpoints or []) for exit_ in road.exits):
        return None
    issue = next(
        (
            z
            for z in issues
            if z.box
            and all(z.box[0] <= x < z.box[2] and z.box[1] <= y < z.box[3] for x, y in (b, c))
        ),
        None,
    )
    if issue is None:
        return None
    banks = np.array([pts[idx - 1], b, c, pts[(j + 1) % n]], np.float64)
    projection = _rays(gray, banks, road, anchors)
    if projection is None:
        return None
    side, ends = projection
    quad = np.int32([b, *ends, c])
    if not cv2.isContourConvex(quad):
        return None
    # Require the original ring and extension to lie on opposite sides of the cap.
    delta = banks[2] - banks[1]
    exterior = cross(delta, ends[0] - banks[1])
    if any(
        exterior * cross(delta, p - banks[1]) >= 0 for i, p in enumerate(pts) if i not in (idx, j)
    ):
        return None
    others = [r for r in plan.roads if r.id != road.id] + plan.exclusions
    if not _clear(gray, quad, others):
        return None
    return issue, side, ends.tolist()


def propose_margins(
    image,
    plan: Plan,
    *,
    pending: int | None = None,
    protected: frozenset[str] = frozenset(),
    review_only: bool = False,
) -> tuple[Plan, int]:
    """The agent only broadens the review box. Retain legacy proposals for offline audits."""
    if not any(z.box for z in plan.unresolved[:pending]):
        return plan, 0
    out = plan.model_copy(deep=True)
    gray = np.asarray(image.convert("L"))
    count = 0
    vertices = sum(len(r.polygon) for r in [*out.roads, *out.exclusions])
    fixed = sum(len(r.fixed_edges) for r in out.roads)
    exits = sum(len(r.exits) for r in out.roads)
    # Only select a mouth that the model flagged before the long-extension check.
    # The unchanged input supplies the other exits, so proposals cannot validate one another.
    available = out.unresolved[:pending]
    for road in out.roads:
        if vertices > 5998 or fixed > 1397 or exits >= 240 or not available:
            break
        # Do not re-open a held projection based on a different original
        # review box, or extend a cap that was just repositioned.
        if road.id in protected:
            continue
        if len(road.polygon) > 382 or len(road.polygon) < 4 or len(road.exits) >= 48:
            continue
        for i in range(len(road.polygon)):
            match = _candidate(gray, out, road, i, available, plan.roads)
            if match is None:
                continue
            issue, side, ends = match
            available = [item for item in available if item is not issue]
            old = road.polygon
            tips = [old[i], old[(i + 1) % len(old)]]
            x, y, r, s = padded_box(tips + ends, image.size)
            x0, y0, r0, s0 = issue.box
            issue.box = [min(x, x0), min(y, y0), max(r, r0), max(s, s0)]
            count += 1
            if review_only:
                # Geometry alone cannot demonstrate a printed continuation.
                # Keep the tips, exit inventory and original reason unchanged.
                break
            road.polygon = old[: i + 1] + ends + old[i + 1 :]
            kept = {v if v < i else v + 2 for v in road.fixed_edges if v != i}
            road.fixed_edges = sorted(kept | {i, i + 1, i + 2})
            used = {e.id for e in road.exits}
            eid = next(f"margin-{v}" for v in range(49) if f"margin-{v}" not in used)
            evidence = f"Provisional {side} exit from {tips} to {ends} along two printed approaches. Verify the clear margin and frame before approval."
            road.exits.append(Exit(id=eid, evidence=evidence, side=side, endpoints=ends))
            road.continuation = (evidence + " Original claim: " + road.continuation)[:2400]
            issue.evidence = (evidence + " Initial uncertainty: " + issue.evidence)[:2400]
            vertices += 2
            fixed += 3  # conservative when the original cap was already fixed
            exits += 1
            break
    return out, count
