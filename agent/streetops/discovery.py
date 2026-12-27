"""Propose complete, bounded street footprints from unclaimed scan evidence."""

from dataclasses import asdict, dataclass
from itertools import islice
from types import SimpleNamespace
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .adjudicate import SLOTS, Option, _symbol, review
from .config import ROOT
from .contracts import Model, Point, function_tool
from .focus import STEP, _inputs, _intrusions, _paint, _unexplained
from .frontage import fit_enclosure
from .masks import fingerprint
from .provider import OPTIONAL_FAILURES, UnusableToolOutput, skipped
from .stencil import Link, PolygonEdit, _window, apply, cells


@dataclass
class Proposal:
    kind: str
    polygon: list[list[int]]
    support: list[float]
    through: bool
    tint: float
    barrier: bool
    lead: bool
    auto: bool = False

    @property
    def score(self):
        return (
            2 * self.auto + self.through + self.lead + sum(self.support) - self.tint - self.barrier
        )


def _near(ring, issues):
    x, y, w, h = cv2.boundingRect(np.int32(ring))
    for i in issues:
        if i.get("box"):
            left, t, r, b = i["box"]
            if left < x + w and x < r and t < y + h and y < b:
                return True
    return False


def _caps(roads):
    """Outward direction is the mean of the two flanking edge directions."""
    for r in roads:
        pts = np.asarray(r["polygon"], float)
        for j in r.get("fixed_edges", []):
            u, a, b, v = pts[[(j + k) % len(pts) for k in (-1, 0, 1, 2)]]
            width = np.linalg.norm(b - a)
            if not 36 <= width <= 720:
                continue
            edges = np.array([a - u, b - v])
            lengths = np.linalg.norm(edges, axis=1)
            if lengths.min() < 16:
                continue
            sides = edges / lengths[:, None]
            if np.dot(*sides) < 0.86:
                continue
            direction = sides.mean(0)
            if abs(direction @ (b - a)) < width * 0.58:
                yield a, b, direction / np.linalg.norm(direction), width


def _fields(image, mask):
    draft = np.uint8(mask[::STEP, ::STEP] > 0)
    color = _paint(image, draft)
    light = np.asarray(image.resize(draft.shape[::-1], Image.Resampling.BOX).convert("L"))
    ridges = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    dark = np.uint8(ridges >= 18)
    return draft, color, dark, cv2.dilate(dark, np.ones((5, 5), np.uint8))


def _project(cap, fields, issues):
    a, b, unit, width = cap
    road, paint, dark, edge = fields
    # Include both banks, a street-width interior and the approach just behind the stop.
    offsets = np.r_[0, np.linspace(0.12, 0.88, 11), 1]
    lengths = np.arange(-24, min(3700, 14 * width), 8)
    grid = (a + offsets[:, None] * (b - a))[None, :, :] + lengths[:, None, None] * unit
    x, y = np.rint(grid / STEP).astype(int).transpose(2, 0, 1)
    h, w = road.shape
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(1)
    end = int(np.flatnonzero(~inside)[0]) if not inside.all() else len(x)
    if end < 14:
        return
    x, y = x[:end], y[:end]
    street = road[y, x][:, 1:-1].mean(1)
    if street[:3].mean() < 0.76 or street[6:10].mean() > 0.22:
        return
    reach = np.flatnonzero(street[8:] > 0.7)
    through = bool(len(reach))
    if through:
        end = 8 + int(reach[0]) + 1
    if end < 14 or lengths[end - 1] < max(72, 0.65 * width):
        return
    central = y[4:end, 1:-1], x[4:end, 1:-1]
    walls = edge[y[4:end, [0, -1]], x[4:end, [0, -1]]].mean(0)
    tint = paint[central].mean()
    barrier = bool((dark[central].mean(1) > 0.82).any())
    if max(walls) < 0.55 or tint > 0.15 or street[4:end].mean() > 0.24:
        return
    ring = (
        np.rint(grid[np.ix_([1, end - 1], [0, -1])][[0, 1, 1, 0], [0, 0, 1, 1]])
        .astype(int)
        .tolist()
    )
    lead = _near(ring, issues)
    if min(walls) < 0.3 and not lead:
        return
    return Proposal(
        "projection",
        ring,
        np.round(walls, 3).tolist(),
        through,
        round(float(tint), 3),
        barrier,
        lead,
        bool(through and not barrier and min(walls) >= 0.85 and tint < 0.025),
    )


def _pair(q, issues):
    ring = q["banks"]
    return Proposal(
        "parallel",
        ring,
        [q["support"]] * 2,
        q["through"],
        q["tint"],
        q["barrier"],
        _near(ring, issues),
    )


def _valid(option, mask):
    win = _window(option.polygon, mask.shape)
    if not win:
        return False
    roi, origin = win
    fill = np.zeros_like(mask[roi])
    cv2.fillPoly(fill, [np.int32(option.polygon) - origin], 255)
    area = cv2.countNonZero(fill)
    if area < 2500:
        return False
    return cv2.countNonZero(fill & mask[roi]) < 0.6 * area


def _pockets(fields, issues, check):
    """Flood unclaimed space between solid banks. Contours may bend or taper."""
    road, paint, dark, edge = fields
    walls = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blocked = walls | paint | road
    adjacent = cv2.dilate(road, np.ones((9, 9), np.uint8))
    h, w = road.shape
    for issue in islice(issues, 64):
        if not issue.get("box"):
            continue
        check()
        a, b, c, d = np.int32(issue["box"]) // STEP
        pad = int(np.clip(min(c - a, d - b) // 3, 12, 72))
        x, y = max(0, a - pad), max(0, b - pad)
        right, bottom = min(w, c + pad), min(h, d + pad)
        view = np.s_[y:bottom, x:right]
        open_area = 1 - blocked[view]
        if not open_area.size or not adjacent[view].any():
            continue
        floor = cv2.morphologyEx(
            open_area, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        contours, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for curve in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(curve)
            if not 400 <= area <= 140000:
                continue
            rect = cv2.minAreaRect(curve)
            narrow, long = sorted(rect[1])
            if narrow < 8 or long < max(32, narrow * 1.55) or area < narrow * long * 0.35:
                continue
            local = np.zeros_like(floor)
            cv2.drawContours(local, [curve], 0, 1, -1)
            if not local[b - y : d - y, a - x : c - x].any():
                continue
            if np.sum(local & adjacent[view]) < min(20, narrow):
                continue
            tint = float(np.sum(local & paint[view]) / area)
            if tint > 0.08:
                continue
            points = curve[:, 0, :]
            u, v = points.T
            fence = edge[view][v, u] != 0
            reaches = adjacent[view][v, u] != 0
            frame = (u + x == 0) | (v + y == 0) | (u + x == w - 1) | (v + y == h - 1)
            # A cropped ROI edge is not a physical boundary.
            anchors = np.mean(fence)
            if anchors < 0.25 or np.mean(fence | reaches | frame) < 0.52:
                continue
            outline = cv2.dilate(local, np.ones((7, 7), np.uint8))
            if not np.any(outline & road[view]):
                continue
            loops, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ring = cv2.approxPolyDP(max(loops, key=cv2.contourArea), max(1.5, narrow * 0.04), True)[
                :, 0, :
            ]
            poly = ((ring + [x, y]) * STEP).tolist()
            yield Proposal(
                "pocket", poly, [round(float(anchors), 3)], False, round(tint, 3), False, True
            )


def discover(image, mask, inventory, suggestions, check, *, pockets=False):
    """No ROI or unresolved issue alone counts as a polygon proposal."""
    if min(mask.shape) < 256 or not mask[::STEP, ::STEP].any():
        return []
    issues = inventory.get("unresolved", [])
    fields = _fields(image, mask)
    options = [_pair(q, issues) for q in suggestions if not q["blocked"] and not q["barrier"]]
    if pockets:
        options = list(_pockets(fields, issues, check))
    for i, cap in enumerate(islice(_caps(inventory["roads"]), 512)):
        if not i % 48:
            check()
        item = _project(cap, fields, issues)
        if item:
            options.append(item)
    selected = []
    for q in sorted(options, key=lambda o: -o.score):
        if _valid(q, mask) and not any(p.polygon == q.polygon for p in selected):
            selected.append(q)
            if len(selected) == 8:
                break
    return selected


def _tangent(pts, j, side, reach):
    """Look back a physical distance along a bank, independent of vertex spacing."""
    start = pts[j % len(pts)]
    for k in range(1, len(pts) - 1):
        delta = start - pts[(j + side * k) % len(pts)]
        length = np.linalg.norm(delta)
        if length >= reach:
            return delta / length


def _ends(roads):
    for road in roads:
        pts = np.asarray(road["polygon"], float)
        for j in road.get("fixed_edges", []):
            a, b = pts[j], pts[(j + 1) % len(pts)]
            width = np.linalg.norm(b - a)
            if not 32 <= width <= 720:
                continue
            reach = np.clip(0.65 * width, 36, 180)
            u = _tangent(pts, j, -1, reach)
            v = _tangent(pts, j + 1, 1, reach)
            if u is None or v is None or u @ v < 0.93:
                continue
            unit = (u + v) / np.linalg.norm(u + v)
            if abs(unit @ (b - a)) <= 0.52 * width:
                yield a, b, unit, width


def _clip(strip, shape):
    """Intersect with paper, retaining a taper if only one side exits first."""
    h, w = shape
    frame = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    area, pts = cv2.intersectConvexConvex(frame, np.float32(strip))
    if area > 0:
        poly = cv2.convexHull(np.rint(pts).astype(np.int32))
        if cv2.contourArea(poly) > 0:
            return poly[:, 0].tolist()


def _track(cap, fields, shape, issues):
    a, b, unit, width = cap
    road, paint, dark, edge = fields
    lengths = np.arange(-24, min(3600, 14 * width), 8)
    grid = a + lengths[:, None, None] * unit + np.linspace(0, 1, 21)[:, None] * (b - a)
    inside = ((grid >= 0) & (grid < shape[::-1])).all(2)
    x, y = np.rint(grid / STEP).astype(int).transpose(2, 0, 1)
    x = x.clip(0, road.shape[1] - 1)
    y = y.clip(0, road.shape[0] - 1)
    core = inside.copy()
    core[:, [0, 1, -2, -1]] = False
    count = core.sum(1)

    def profile(layer):
        return (layer[y, x] * core).sum(1) / np.maximum(1, count)

    street, tint, ink = map(profile, (road, paint, dark))
    if street[:3].mean() < 0.8 or street[6:10].mean() > 0.2:
        return
    # Stop on loss of cross section, a transverse wall, a colored obstruction
    # or the opposite mouth. Never scan through a building to find another road.
    limit = (count < 3) | (ink > 0.78) | (street > 0.58)
    limit[:-2] |= np.convolve(tint, np.ones(3) / 3, "valid") > 0.22
    stops = np.flatnonzero(limit[5:]) + 5
    end = int(stops[0]) if len(stops) else len(lengths) - 1
    if lengths[end] < max(96, 0.95 * width):
        return
    through = bool(street[end] > 0.58 and tint[end] < 0.12)
    barrier = bool(ink[end] > 0.78 or tint[end] > 0.12)
    walls = edge[y[4:end, [0, -1]], x[4:end, [0, -1]]]
    valid = inside[4:end, [0, -1]]
    support = (walls * valid).sum(0) / np.maximum(1, valid.sum(0))
    support[valid.sum(0) < 9] = 0
    avg = float(tint[4:end].mean())
    if max(support) < 0.42 or avg > 0.10 or street[4:end].mean() > 0.18:
        return
    tip = lengths[end] + (12 if through else -4)
    strip = [a - unit * 12, a + unit * tip, b + unit * tip, b - unit * 12]
    ring = _clip(strip, shape)
    if not ring:
        return
    lead = _near(ring, issues)
    if min(support) < 0.24 and not (lead or max(support) >= 0.68):
        return
    return Proposal(
        "tangent",
        ring,
        np.round(support, 3).tolist(),
        through,
        round(avg, 3),
        barrier,
        lead,
        bool(through and not barrier and min(support) >= 0.85 and avg < 0.025),
    )


def continuations(fields, mask, inventory, check, *, with_caps=False):
    candidates = []
    for j, cap in enumerate(islice(_ends(inventory["roads"]), 512)):
        if j % 32 == 0:
            check()
        item = _track(cap, fields, mask.shape, inventory.get("unresolved", []))
        if item and _valid(item, mask):
            candidates.append((item, cap))
    picked = []
    for q, cap in sorted(candidates, key=lambda v: -v[0].score):
        if any(
            cv2.intersectConvexConvex(np.int32(q.polygon), np.int32(r.polygon))[0]
            > 0.50 * min(cv2.contourArea(np.int32(e.polygon)) for e in (q, r))
            for r, _ in picked
        ):
            continue
        picked.append((q, cap))
        if len(picked) == 4:
            break
    return picked if with_caps else [q for q, _ in picked]


class Footprint(Model):
    target: int = Field(ge=1, le=4)
    action: Literal["add", "remove"]
    fact: str = Field(min_length=1, max_length=320)
    verdict: Literal["apply", "review"]
    polygon: list[Point] = Field(min_length=3, max_length=48)


class Footprints(Model):
    edits: list[Footprint] = Field(max_length=6)


def _locations(fields, inventory, size):
    """One slate for network gaps, independent projected ends and material conflicts."""
    road, paint, _, _ = fields
    issues = inventory.get("unresolved", [])
    boxes = [SimpleNamespace(box=i.get("box")) for i in issues]
    priorities = sorted(_unexplained(road, paint, boxes), reverse=True)
    conflicts = sorted(_intrusions(road, paint), reverse=True)
    ends = []
    for cap in islice(_caps(inventory["roads"]), 512):
        q = _project(cap, fields, issues)
        if q:
            ends.append((q.score, "add", np.mean(q.polygon, axis=0).astype(int).tolist()))
    w, h = size
    targets = []
    for _, action, (x, y) in (
        priorities[:2] + conflicts[:1] + sorted(ends, reverse=True) + priorities[2:]
    ):
        if any(np.hypot(x - f["at"][0], y - f["at"][1]) < 480 for f in targets):
            continue
        u = max(0, min(w - 3328, x - 1664))
        v = max(0, min(h - 3328, y - 1664))
        box = [u, v, min(w, u + 3328), min(h, v + 3328)]
        targets.append(
            dict(
                target=len(targets) + 1,
                at=[x, y],
                box=box,
                question="inspect walls" if action == "remove" else "inspect opening",
            )
        )
        if len(targets) == 4:
            break
    return targets


def _request(agent, fields, items):
    name, step = "propose_footprints", "discover.0"
    args = [
        function_tool(
            name,
            Footprints,
            "Trace supported additions and building removals from visible street evidence.",
        )
    ]
    guide = "\n\n".join(
        (ROOT / "policy" / p).read_text().strip() for p in ("evidence.txt", "footprints.txt")
    )
    agent.check()
    try:
        response = agent.gateway.call(
            step, guide, list(_inputs(agent.source, fields[0], items, network=True)), args, 3584
        )
    except OPTIONAL_FAILURES as exc:
        agent.log("footprint_skip", dict(reason=skipped(agent, step, exc)))
        return []
    agent.log("proposal", dict(step=step, tool=name))
    try:
        if response["name"] != name:
            raise ValueError("Unexpected footprint tool")
        answer = Footprints.model_validate(response["arguments"])
        if any(e.target > len(items) for e in answer.edits):
            raise ValueError("Unknown footprint target")
    except (KeyError, TypeError, ValueError):
        agent.log("tool_rejected", dict(step=step, category="footprint"))
        skipped(agent, step, UnusableToolOutput())
        return []
    agent.log(
        "tool_valid", dict(step=step, tool=name, input_sha256=fingerprint(response["arguments"]))
    )
    return answer.edits


def _admissible(edit, window, mask, paint):
    x, y, u, v = window
    ring = edit.polygon
    if not all(x <= a < u and y <= b < v for a, b in ring):
        return "outside"
    win = _window(ring, mask.shape)
    if not win:
        return "invalid"
    roi, origin = win
    local = mask[roi]
    fill = np.zeros_like(local)
    cv2.fillPoly(fill, [np.int32(ring) - origin], 1)
    delta = (fill != 0) & ((local == 0) if edit.action == "add" else (local > 0))
    if delta.sum() < 64:
        return "empty"
    ys, xs = np.nonzero(delta[::STEP, ::STEP])
    if not len(xs):
        return "empty"
    fraction = paint[ys + origin[1] // STEP, xs + origin[0] // STEP].mean()
    if edit.action == "remove" and fraction < 0.12:
        return "unpainted"
    if edit.action == "add" and fraction > 0.15:
        return "painted"
    return "eligible"


def _visual(agent, mask, inventory):
    if min(mask.shape) < 256 or not mask[::STEP, ::STEP].any():
        return mask, [], []
    fields = _fields(agent.source, mask)
    items = _locations(fields, inventory, agent.source.size)
    agent.log("search_windows", dict(items=items))
    if not items:
        return mask, [], []
    proposals = []
    edits = []
    for edit in _request(agent, fields, items):
        status = _admissible(edit, items[edit.target - 1]["box"], mask, fields[1])
        if status == "eligible":
            if edit.verdict == "apply":
                edits.append(PolygonEdit(edit.action, "visual", edit.polygon))
            else:
                status = "review"
        proposals.append(dict(**edit.model_dump(), kind="visual", outcome=status))
    out, records = apply(
        mask,
        edits,
        inventory["roads"],
        [e["polygon"] for e in inventory["exclusions"]],
        agent.check,
    )
    return out, proposals, records


def _wall_options(agent, mask):
    """Offer an actual closed printed cell, never a rectangle around just a color cue."""
    for e in cells(agent.source, mask, agent.check):
        if _symbol(e):
            continue
        poly = fit_enclosure(agent.source, e.polygon)
        win = _window(poly, mask.shape)
        if win:
            roi, origin = win
            conflict = np.zeros_like(mask[roi])
            cv2.fillPoly(conflict, [np.int32(poly) - origin], 255)
            if cv2.countNonZero(conflict & mask[roi]) >= 1024:
                yield PolygonEdit("remove", e.evidence, poly)


def _vote(agent, mask, inventory, proposals, *, strict=False):
    """A vote only authorizes the exact, prechecked local footprint."""
    checks, log, held = [], [], []
    pixel_limit = cv2.countNonZero(mask) * 0.10 if strict else None
    for entry in proposals:
        if strict:
            from .reconstruct import end_evidence, limit_fit, rebuild

            proposal, cap = entry
            agent.check()
            fit = rebuild(agent.source, mask, proposal.polygon, cap, proposal.through)
            fit = limit_fit(agent.source, mask, proposal.polygon, cap, fit, pixel_limit)
            row = dict(asdict(proposal), method=fit.method, conflict_px=fit.conflict_px, auto=False)
            if not fit.polygon:
                held.append(dict(row, action="add", outcome="held", reason="obstructed"))
                continue
            edit = Link("add", proposal.kind, fit.polygon, fit.mouths, proposal.polygon)
            row.update(
                polygon=edit.polygon,
                through=len(fit.mouths) == 2,
                end_evidence=end_evidence(agent.source, mask.shape, cap, fit),
            )
            if fit.method != "original":
                row["previous_polygon"] = proposal.polygon
        else:
            edit = PolygonEdit("add", entry.kind, entry.polygon)
            row = asdict(entry)
        checks.append((edit, row))
    for edit in islice(_wall_options(agent, mask), SLOTS - len(checks)):
        checks.append((edit, dict(kind=edit.evidence, polygon=edit.polygon)))
    exclusions = [e["polygon"] for e in inventory["exclusions"]]
    if strict and checks:
        # Use the identical validators at publication. A previous accepted edit
        # may have altered the local connectivity or consumed the area budget.
        _, dry = apply(
            mask,
            [e for e, _ in checks],
            inventory["roads"],
            exclusions,
            agent.check,
            strict=True,
            preview=True,
        )
        available = []
        for (edit, row), result in zip(checks, dry, strict=True):
            if result["outcome"] == "eligible":
                available.append((edit, row))
            else:
                held.append(
                    dict(
                        row,
                        action=edit.action,
                        auto=False,
                        outcome="held",
                        reason=result["outcome"],
                    )
                )
        checks = available
    votes = review(agent, mask, [Option(e) for e, _ in checks])
    edits, frontages = [], set()
    for (edit, row), vote in zip(checks, votes, strict=True):
        approve = vote["verdict"] in {"street", "building", "frontage"}
        row.update(
            vote, action=edit.action, auto=False, outcome="eligible" if approve else vote["verdict"]
        )
        log.append(row)
        if approve and strict and row.get("end_evidence") == "unconfirmed":
            # Preserve the model finding and exact candidate for the reviewer,
            # but don't commit an extension supported only by a single wall.
            row.update(outcome="held", reason="unconfirmed_end")
            continue
        if approve:
            if vote["verdict"] == "frontage":
                frontages.add(len(edits))
            edits.append(edit)
    out, records = apply(
        mask, edits, inventory["roads"], exclusions, agent.check, frontages=frontages, strict=strict
    )
    if strict:
        for row, result in zip(
            (r for r in log if r["outcome"] == "eligible"), records, strict=True
        ):
            if result["outcome"] != "applied":
                row.update(outcome="held", reason=result["outcome"])
    return out, log + held, records


def complete(agent, mask, inventory, suggestions):
    if agent.guard == "footprints":
        return _visual(agent, mask, inventory)
    if agent.guard in {"tangents", "arbiter", "reconstruct"}:
        if min(mask.shape) < 256 or not mask[::STEP, ::STEP].any():
            return mask, [], []
        strict = agent.guard == "reconstruct"
        proposals = continuations(
            _fields(agent.source, mask), mask, inventory, agent.check, with_caps=strict
        )
        if agent.guard in ("arbiter", "reconstruct"):
            return _vote(agent, mask, inventory, proposals, strict=strict)
    else:
        proposals = discover(
            agent.source,
            mask,
            inventory,
            suggestions,
            agent.check,
            pockets=agent.guard == "pockets",
        )
    edits = [PolygonEdit("add", q.kind, q.polygon) for q in proposals if q.auto]
    exclusions = [e["polygon"] for e in inventory["exclusions"]]
    out, records = apply(mask, edits, inventory["roads"], exclusions, agent.check)
    return out, [asdict(q) for q in proposals], records
