"""Use visual context to adjudicate native, bounded counterfactual edits."""

from dataclasses import asdict, dataclass
from itertools import islice
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import ROOT
from .contracts import Model, function_tool
from .frontage import fit_enclosure, shoulders
from .masks import fingerprint
from .provider import OPTIONAL_FAILURES, UnusableToolOutput, pixels, skipped, text
from .render import padded_box
from .stencil import (
    Link,
    PolygonEdit,
    _envelope,
    _overlaps,
    _window,
    apply,
    cells,
    footprint,
    seams,
)

SLOTS = 6


@dataclass(frozen=True)
class Option:
    edit: PolygonEdit
    exclusion: int | None = None


class Vote(Model):
    target: int = Field(ge=1, le=SLOTS)
    verdict: Literal["street", "building", "keep", "uncertain"]
    fact: str = Field(min_length=1, max_length=280)


class Votes(Model):
    votes: list[Vote] = Field(min_length=1, max_length=SLOTS)


def opposed(footprint, road):
    """Sample both long faces independently. They may meet around a short tip."""
    (x, y), (w, h), angle = cv2.minAreaRect(cv2.findNonZero(footprint))
    if min(w, h) < 4 or max(w, h) < 2.2 * min(w, h):
        return False
    theta = np.deg2rad(angle + (90 if w < h else 0))
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    spine = [x, y] + np.linspace(-0.40, 0.40, 35)[:, None] * max(w, h) * u
    pts = np.int32(
        np.rint(spine[None] + np.array([-1, 1])[:, None, None] * (min(w, h) / 2 + 7) * v)
    )
    if (pts < 0).any() or (pts >= road.shape[::-1]).any():
        return False
    contact = road[pts[..., 1], pts[..., 0]] != 0
    return bool(contact.all(axis=0).mean() >= 0.8)


def lateral_mouth(mask, banks):
    """Extend a bounded pair up to a lateral junction. The image vote still decides."""
    corners = np.float64(banks)
    for a, b, c, d in ((0, 3, 1, 2), (1, 2, 0, 3)):
        start, end = corners[a], corners[b]
        along = start + end - corners[c] - corners[d]
        unit = along / max(1, np.linalg.norm(along))
        width = np.linalg.norm(end - start)
        # Find one sustained opening bounded by a return. Never extend to
        # the end of this search interval just because the scan is blank.
        dist = np.arange(0, int(min(500, width * 2.8)), 2)
        if len(dist) < 12:
            continue
        points = start + np.array([-0.18, -0.05, 0.2, 0.5, 0.8, 1.05, 1.18])[:, None] * (
            end - start
        )
        rays = points[None] + dist[:, None, None] * unit
        ij = np.int32(np.rint(rays))
        if (ij < 0).any() or (ij >= mask.shape[::-1]).any():
            continue
        field = mask[ij[..., 1], ij[..., 0]] != 0
        if field[:4, 2:5].any():
            continue
        side = field[:, :2].all(1) | field[:, 5:].all(1)
        runs = np.flatnonzero(np.diff(np.int8(np.r_[False, side, False]))).reshape(-1, 2)
        for lo, hi in runs:
            if hi == len(dist) or (hi - lo) * 2 < 0.35 * width or lo * 2 > width * 1.5:
                continue
            if field[:hi, 2:5].mean() > 0.12:
                break
            corners[[a, b]] += dist[hi - 1] * unit
            break
    poly = np.int32(np.rint(corners))
    return poly.tolist() if cv2.isContourConvex(poly) else banks


class LocalVote(Vote):
    verdict: Literal["street", "frontage", "building", "keep", "uncertain"]


class LocalVotes(Model):
    votes: list[LocalVote] = Field(min_length=1, max_length=SLOTS)


def crossings(before, mask, cuts, check, *, local=False):
    """Localize a contradiction where a negative stroke clips through a road."""
    if not before:
        return
    for i, ring in enumerate(cuts):
        check()
        x, y, w, h = cv2.boundingRect(ring)
        if w * h > 5_000_000 or x < 0 or y < 0 or x + w > mask.shape[1] or y + h > mask.shape[0]:
            continue
        roi = np.s_[y : y + h, x : x + w]
        area = np.zeros((h, w), np.uint8)
        origin = np.int32([x, y])
        cv2.fillPoly(area, [ring - origin], 255)
        area &= before[0][roi] & ~mask[roi]
        contours = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for p in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            if not 1000 <= cv2.contourArea(p) <= 250_000:
                continue
            poly = cv2.approxPolyDP(p, 1.5, True).reshape(-1, 2)
            points = (poly + origin).tolist()
            win = _window(points, mask.shape)
            if not win:
                continue
            region, origin2 = win
            footprint = np.zeros_like(mask[region])
            cv2.fillPoly(footprint, [np.int32(points) - origin2], 255)
            if cv2.countNonZero(footprint & ~before[0][region]) > 0.03 * cv2.countNonZero(
                footprint
            ):
                continue
            # Look for independent approaches or local support along opposing faces.
            edge = cv2.dilate(footprint, np.ones((9, 9), np.uint8)) & mask[region] & ~footprint
            stats = cv2.connectedComponentsWithStats(edge, connectivity=8)[2]
            if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 100) >= 2 or (
                local and opposed(footprint, mask[region])
            ):
                yield Option(PolygonEdit("add", "cross_cut", points), i)


def approaches(mask, suggestions, cuts, *, local=False):
    """Offer two supported banks with one mouth, even if the other end is uncertain."""
    for q in suggestions:
        if (
            q["barrier"]
            or q["support"] < 0.80
            or q["face"] < 0.35
            or q["tint"] > 0.05
            or q["length"] < 2.5 * q["width"]
            or not cv2.isContourConvex(np.int32(q["banks"]))
        ):
            continue
        banks = lateral_mouth(mask, q["banks"]) if local and not q["through"] else q["banks"]
        win = _window(banks, mask.shape)
        if not win:
            continue
        roi, origin = win
        crop = mask[roi]
        fill = np.zeros_like(crop)
        cv2.fillPoly(fill, [np.int32(banks) - origin], 255)
        if cv2.countNonZero(fill & crop) > 0.15 * cv2.countNonZero(fill):
            continue
        blocked = [i for i, r in enumerate(cuts) if _overlaps(fill, origin, [r])]
        if len(blocked) <= 1:
            yield Option(PolygonEdit("add", "approach", banks), blocked[0] if blocked else None)


def _symbol(edit):
    # Compact, nearly round isolated marks are poor building hypotheses.
    points = np.int32(edit.polygon)
    (_, _), radius = cv2.minEnclosingCircle(points)
    return radius < 80 and cv2.contourArea(cv2.convexHull(points)) > 0.78 * np.pi * radius**2


def propose(image, mask, cuts, before, suggestions, check, *, local=False):
    adds = [
        *crossings(before, mask, cuts, check, local=local),
        *approaches(mask, suggestions, cuts, local=local),
    ]
    remove = [Option(e) for e in cells(image, mask, check) if not _symbol(e)]
    return (adds[:3] + remove[:3] + adds[3:] + remove[3:])[:SLOTS]


def _contacts(edit, mask, scale):
    """Locate material boundaries that disappear at whole-proposal scale.

    Keep both pixels and coordinates native. Ignore rounding seams and never
    spend detail views on an unmodified envelope or a clear full-scale crop.
    """
    if not isinstance(edit, Link) or edit.polygon == edit.envelope or scale * 7 >= 3:
        return
    region, origin = _window(edit.polygon, mask.shape)
    old = mask[region]
    ink = footprint(edit, old, origin)
    omitted = _envelope(edit.envelope, old.shape, origin) & ~old & ~ink
    solid = cv2.erode(omitted, np.ones((3, 3), np.uint8))
    boundary = cv2.dilate(solid, np.ones((5, 5), np.uint8)) & ink
    n, labels, stats, centers = cv2.connectedComponentsWithStats(boundary, connectivity=8)
    a, b = np.float64(edit.mouths[0])
    axis = np.array([b[1] - a[1], a[0] - b[0]])
    axis /= np.linalg.norm(axis)
    stations = (np.float64(edit.polygon) - a) @ axis
    if abs(stations.min()) > abs(stations.max()):
        axis = -axis
        stations = -stations
    for k in sorted(range(1, n), key=lambda k: -stats[k, cv2.CC_STAT_AREA]):
        if stats[k, cv2.CC_STAT_AREA] < 16:
            break
        # If a long contact runs up the flank and across the stop, a centroid
        # can place the very end outside the crop. Center the terminal face.
        x, y, w, h = stats[k, :4]
        rows, cols = np.nonzero(labels[y : y + h, x : x + w] == k)
        sites = np.column_stack([cols + x, rows + y]) + origin
        on_end = (sites - a) @ axis >= stations.max() - 7
        aim = sites[on_end].mean(axis=0) if on_end.any() else centers[k] + origin
        yield np.int32(np.rint(aim))


def _overlay(scan, road, change, adding):
    for field, tint, alpha in [
        (road, (7, 100, 250), 95),
        (change, (252, 107, 0) if adding else (228, 12, 132), 175),
    ]:
        matte = Image.fromarray(field).resize(scan.size, Image.Resampling.BOX)
        scan.paste(tint, mask=matte.point(lambda v, a=alpha: v * a / 255))
    return scan


def views(image, mask, options, *, local=False, details=None):
    picked = []

    yield text(dict(targets=len(options)))
    for n, option in enumerate(options, 1):
        p = option.edit
        ring = np.int32(p.polygon)
        _, _, w, h = cv2.boundingRect(ring)
        pad = max(270, min(780, max(w, h)))
        if local:
            pad = max(500, min(1150, max(w, h))) if p.action == "add" else max(375, pad)
        box = padded_box(p.polygon, image.size, pad)
        x, y, u, v = box
        scan = image.crop(box).convert("RGB")
        scan.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        yield from pixels(scan, dict(target=n, operation=p.action, view="original"))
        preview = scan.copy()
        preview.thumbnail((600, 600))
        road = mask[y:v, x:u]
        change = footprint(p, road, np.int32([x, y]))
        adding = p.action == "add"
        _overlay(preview, road, change, adding)
        yield from pixels(preview, dict(target=n, view="registered proposal"))
        if len(picked) >= 2:
            continue
        scale = min(preview.width / (u - x), preview.height / (v - y))
        for point in _contacts(p, mask, scale):
            # Use the exact change already shown. Repainting inside a new
            # 512 px window could clip diagonal strokes differently.
            origin = np.clip(point - 256, [x, y], np.maximum([x, y], [u - 512, v - 512]))
            left, top = map(int, origin)
            right, bottom = min(u, left + 512), min(v, top + 512)
            if any(np.max(np.abs(other - origin)) < 256 for other in picked):
                continue
            picked.append(origin)
            bounds = [left, top, right, bottom]
            if details is not None:
                details.append(dict(target=n, box=bounds, preview_scale=round(scale, 4)))
            sl = np.s_[top - y : bottom - y, left - x : right - x]
            raw = image.crop(bounds).convert("RGB")
            yield from pixels(raw, dict(target=n, view="same target, native contact, original"))
            yield from pixels(
                _overlay(raw, road[sl], change[sl], adding),
                dict(target=n, view="same contact, exact proposed change at scan resolution"),
            )
            if len(picked) == 2:
                break


def review(agent, mask, options):
    """Only candidate IDs cross the tool boundary. An invalid vote cannot move a vertex."""
    if not options:
        return []
    tool, step = "decide_polygons", "repair.0"
    local = getattr(agent, "guard", None) in {
        "local_review",
        "bank_review",
        "arbiter",
        "reconstruct",
    }
    schema = LocalVotes if local else Votes
    args = [function_tool(tool, schema, "Vote on every proposed street or building correction.")]
    agent.check()
    guide = (ROOT / "policy" / "adjudicate.txt").read_text().strip()
    if local:
        guide += "\n\n" + (ROOT / "policy" / "local_review.txt").read_text().strip()
    if getattr(agent, "guard", None) in ("arbiter", "reconstruct"):
        guide += "\n\n" + (ROOT / "policy" / "continuations.txt").read_text().strip()
    details = []
    content = list(views(agent.source, mask, options, local=local, details=details))
    if details:
        agent.log("review_detail", dict(step=step, windows=details))
    try:
        answer = agent.gateway.call(step, guide, content, args, 1536)
    except OPTIONAL_FAILURES as exc:
        verdict = skipped(agent, step, exc)
    else:
        agent.log("proposal", dict(step=step, tool=tool))
        try:
            if answer["name"] != tool:
                raise ValueError("Unexpected review tool")
            votes = sorted(schema.model_validate(answer["arguments"]).votes, key=lambda v: v.target)
            if [v.target for v in votes] != list(range(1, len(options) + 1)):
                raise ValueError("Expected exactly one vote per polygon")
            for v, q in zip(votes, options, strict=True):
                if (v.verdict == "street" and q.edit.action != "add") or (
                    v.verdict in {"frontage", "building"} and q.edit.action != "remove"
                ):
                    raise ValueError("Vote does not match proposed action")
        except (KeyError, TypeError, ValueError):
            agent.log("tool_rejected", dict(step=step, category="polygon"))
            verdict = skipped(agent, step, UnusableToolOutput())
        else:
            agent.log(
                "tool_valid",
                dict(step=step, tool=tool, input_sha256=fingerprint(answer["arguments"])),
            )
            return [v.model_dump() for v in votes]
    return [dict(target=i + 1, verdict=verdict, fact="") for i in range(len(options))]


def inspect(agent, mask, inventory, cuts, before, suggestions):
    if not mask.any():
        return mask, [], []
    roads = inventory["roads"]
    edits = list(islice(seams(agent.source, mask, roads), 6))
    options = propose(
        agent.source,
        mask,
        cuts,
        before,
        suggestions,
        agent.check,
        local=getattr(agent, "guard", None) in {"local_review", "bank_review"},
    )
    if getattr(agent, "guard", None) == "bank_review":
        # Refine the shape BEFORE the vote. The model sees the actual proposed delta.
        options = [
            Option(PolygonEdit("remove", "closed_ink", fit_enclosure(agent.source, q.edit.polygon)))
            if q.edit.evidence == "closed_ink"
            else q
            for q in options
        ]
    votes = review(agent, mask, options)
    decisions = []
    overrides = {}
    frontages = set()
    for option, v in zip(options, votes, strict=True):
        decisions.append({**asdict(option), **v})
        if v["verdict"] in {"street", "building", "frontage"}:
            if v["verdict"] == "frontage":
                frontages.add(len(edits))
            if option.exclusion is not None:
                overrides[len(edits)] = option.exclusion
            edits.append(option.edit)
    if getattr(agent, "guard", None) == "bank_review":
        for ring in islice(
            shoulders(agent.source, mask, roads, agent.check), min(4, 16 - len(edits))
        ):
            edits.append(PolygonEdit("add", "printed_shoulder", ring))
    result, actions = apply(
        mask, edits, roads, cuts, agent.check, overrides=overrides, frontages=frontages
    )
    return result, actions, decisions
