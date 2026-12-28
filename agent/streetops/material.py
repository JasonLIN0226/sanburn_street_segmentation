"""Independent, local evidence checks on the union, after the model has voted.

A misplaced bank can cross many short polygon edges or even surround several
buildings. Look for contiguous runs of *closed*, separately printed rooms.
Neither a patch of colour nor a single wall is evidence enough to cut a street.
"""

import cv2
import numpy as np
from PIL import Image

from . import topology
from .stencil import PolygonEdit, _commit, _overlaps, _window, footprint

_STEP = 3
_JOIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def _interior(contour, x, y, w, h):
    """Leave half a bank width untouched at both ends of a long frontage."""
    pts = cv2.boxPoints(cv2.minAreaRect(contour))
    edges = np.diff(pts[:3], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.max() <= 3 * lengths.min():
        return contour, False
    axis = edges[np.argmax(lengths)] / lengths.max()
    inner = pts.mean(axis=0)
    along = (lengths.max() - lengths.min()) / 2
    strip = np.zeros((h, w), np.uint8)
    cv2.drawContours(strip, [contour], 0, 1, cv2.FILLED, offset=(-x, -y))
    dy, dx = np.ogrid[y : y + h, x : x + w]
    strip[np.abs((dx - inner[0]) * axis[0] + (dy - inner[1]) * axis[1]) > along] = 0
    trimmed = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[0]
    return (trimmed[0] if len(trimmed) == 1 else None), True


def _faces(image, mask, check, ports):
    road = mask[1::_STEP, 1::_STEP] != 0
    size = road.shape[::-1]
    small = image.resize(size, Image.Resampling.BOX).convert("RGB")
    lab = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB)
    sample = lab[::4, ::4][road[::4, ::4]]
    if len(sample) < 128:
        return
    paper = np.median(sample[sample[:, 0] >= np.median(sample[:, 0])], axis=0)
    light = lab[:, :, 0]
    ridge = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    wall = cv2.morphologyEx(
        np.uint8((ridge >= 29) & (light < paper[0] - 37)), cv2.MORPH_CLOSE, topology.NEIGHBORS
    )
    check()
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - wall, connectivity=4)
    da, db = [lab[:, :, j].astype(np.float32) - np.float32(paper[j]) for j in (1, 2)]
    tinted = (da * da + db * db >= 49) & (light > 72)
    # Only bounded faces. Ignore open ink reaching the page and very large
    # backdrops. Check interiors before joining across narrow partition walls.
    x, y, w, h, a = stats.T
    ids = np.flatnonzero(
        (x > 1)
        & (y > 1)
        & (x + w < size[0] - 1)
        & (y + h < size[1] - 1)
        & (a >= 260)
        & (w * h <= 550_000)
    )
    del da, db, lab, light, wall, ridge
    filled = np.zeros(road.shape, np.uint8)
    for j, idx in enumerate(ids):
        if j % 128 == 0:
            check()
        u, v, b, d, _ = stats[idx].tolist()
        sl = np.s_[v : v + d, u : u + b]
        face = labels[sl] == idx
        if tinted[sl][face].mean() >= 0.74:
            filled[sl][face] = 1
    closed = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, _JOIN)
    # Intersect before fitting, so an unrelated part of a huge city block
    # cannot alter this edge. Keep a small overhang across the draft boundary.
    cv2.drawContours(
        closed,
        cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        -1,
        1,
        cv2.FILLED,
    )
    footprint = closed & cv2.dilate(np.uint8(road), topology.NEIGHBORS, iterations=15)
    for line in ports:
        a, b = np.rint((line + 0.5) * size / image.size - 0.5).astype(np.int32)
        cv2.line(footprint, a, b, 0, 15)
    footprint = cv2.morphologyEx(footprint, cv2.MORPH_CLOSE, _JOIN)
    footprint = cv2.morphologyEx(footprint, cv2.MORPH_OPEN, _JOIN)
    contours, _ = cv2.findContours(footprint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 1800:
            break
        check()
        x, y, w, h = cv2.boundingRect(contour)
        if w * h > 530_000 or min(w, h) < 20:
            continue
        contour, clipped = _interior(contour, x, y, w, h)
        if contour is None:
            continue
        # Recheck the simplified, actually proposed footprint. A filled court
        # or a coloured perimeter must not license a cut over open paper.
        for eps in (2, 3, 4, 5, 6, 7):
            poly = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
            if len(poly) <= 48:
                break
        if not 3 <= len(poly) <= 48:
            continue
        witness = road, filled, tinted, labels
        evidence = _proof(poly, (x, y, w, h), witness)
        if evidence is None:
            continue
        native = np.rint((poly + 0.5) * np.array(image.size) / size - 0.5).astype(int)
        record = dict(polygon=native.tolist(), **evidence)
        yield record, (filled, tinted, paper) if clipped else None, witness


def _proof(poly, bounds, witness):
    """Recheck a proposed footprint on the original closed cells."""
    x, y, w, h = bounds
    road, filled, tinted, labels = witness
    sl = np.s_[y : y + h, x : x + w]
    patch = np.zeros((h, w), np.uint8)
    cv2.fillPoly(patch, [poly - np.int32([x, y])], 1)
    patch &= np.uint8(road[sl])
    area = cv2.countNonZero(patch)
    if area < 1800:
        return
    depth = cv2.distanceTransform(np.pad(patch, 1), cv2.DIST_L2, 5).max()
    if depth < 10:
        return
    hit = patch != 0
    cover = float(filled[sl][hit].mean())
    paint = float(tinted[sl][hit].mean())
    if cover < 0.64 or paint < 0.72:
        return
    # Keep any substantial island of unprinted paper, including a courtyard.
    unknown = patch & (1 - cv2.dilate(filled[sl], _JOIN)) & np.uint8(~tinted[sl])
    if cv2.distanceTransform(np.pad(unknown, 1), cv2.DIST_L2, 5).max() > 7:
        return
    _, counts = np.unique(labels[sl][hit & (filled[sl] != 0)], return_counts=True)
    faces = int((counts >= max(100, 0.025 * area)).sum())
    if faces < 2:
        return
    return dict(
        cells=faces,
        paint=round(paint, 3),
        fill=round(cover, 3),
        depth_px=round(float(depth) * _STEP),
        estimated_px=area * _STEP**2,
    )


def _unblocked(edit, mask, held, witness):
    """Propose only a separately verified subset outside all dry-run vetoes."""
    roi, origin = _window(edit.polygon, mask.shape)
    old = mask[roi]
    full = footprint(edit, old, origin)
    # Preserve the overhang beyond the draft, otherwise a removal could
    # leave a spurious strip of street along the edge. Erode before polygon
    # simplification and still require exact native containment afterwards.
    region = np.zeros_like(old)
    reserved = np.zeros_like(old)
    cv2.fillPoly(region, [np.int32(edit.polygon) - origin], 255)
    for ring in held:
        cv2.fillPoly(reserved, [np.int32(ring) - origin], 255)
    free = cv2.erode(region & ~cv2.dilate(reserved, topology.CLEARANCE), topology.CLEARANCE)
    parts, _ = cv2.findContours(free, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not parts:
        return
    component = max(parts, key=cv2.contourArea)
    poly = cv2.approxPolyDP(component, 2, True).reshape(-1, 2)
    if not 3 <= len(poly) <= 48:
        return
    subset = PolygonEdit("remove", "closed_ink", (poly + origin).tolist())
    changed = footprint(subset, old, origin)
    if cv2.countNonZero(changed & ~full) or cv2.countNonZero(changed) < 0.64 * cv2.countNonZero(
        full
    ):
        return
    # The surviving region must independently meet every original face test,
    # including the number of separate closed, painted rooms.
    size = np.array(witness[0].shape[::-1])
    small = np.rint((poly + origin + 0.5) * size / mask.shape[::-1] - 0.5).astype(np.int32)
    evidence = _proof(small, cv2.boundingRect(small), witness)
    if evidence:
        return subset, evidence


def _fit_stroke(rgb, starts, normal, exposed):
    """Locate one printed stroke near a room front, independently of draft vertices."""
    offset = np.arange(-48, 49)
    grid = np.float32(starts[:, None] + offset[:, None] * normal)
    strip = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR)
    light = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Prefer a stroke with a dark body over the thin parallel mark often
    # printed just in front of it. Measure contrast against BOTH shoulders.
    side = cv2.dilate(light, np.ones((1, 7), np.uint8))
    margin = np.minimum(np.roll(side, 11, 1), np.roll(side, -11, 1))
    strength = cv2.GaussianBlur(margin - light, (9, 3), 1.8)
    strength[:, abs(offset) > 26] = 0
    ok = exposed & (strength.max(1) >= 48)
    if ok.mean() < 0.5:
        return
    hits = offset[strength.argmax(1)]
    station = np.arange(len(hits))
    slope, base = 0, np.median(hits[ok])
    for tolerance in (9, 5, 4):
        near = ok & (abs(hits - slope * station - base) <= tolerance)
        if near.mean() < 0.5:
            return
        slope, base = np.polyfit(station[near], hits[near], 1)
    line = slope * station + base
    if np.max(abs(line)) <= 26:
        return starts + line[:, None] * normal


def _aligned_bank(image, mask, face, support, roads, guards, ports):
    """Replace a clipped seed only where a whole run has native wall evidence."""
    from .frontage import _ink_samples

    seed = np.int32(face["polygon"])
    box = cv2.boxPoints(cv2.minAreaRect(seed))
    if np.linalg.norm(box[1] - box[0]) < np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, 1, axis=0)
    length, width = np.linalg.norm(np.diff(box[:3], axis=0), axis=1)
    # The long footprint has already lost one width to the two safety insets.
    if length < 2 * width or not 64 <= width <= 512:
        return
    # A corner or a second street must never supply the missing evidence.
    center = tuple(map(float, box.mean(axis=0)))
    owners = [r for r in roads if cv2.pointPolygonTest(np.int32(r["polygon"]), center, False) > 0]
    if len(owners) != 1:
        return
    owner = owners[0]
    other = [r["polygon"] for r in roads if r is not owner]
    fixed = [
        np.int32([owner["polygon"][i], owner["polygon"][(i + 1) % len(owner["polygon"])]])
        for i in owner.get("fixed_edges", ())
    ]
    along = (box[1] - box[0]) / length
    extent = box + np.array([-1, 1, 1, -1])[:, None] * along * width / 2
    window = _window(np.rint(extent).astype(int).tolist(), mask.shape)
    if not window:
        return
    roi, origin = window
    road = mask[roi]
    blocked = np.zeros_like(road)
    for poly in guards + other:
        cv2.fillPoly(blocked, [np.int32(poly) - origin], 1)
    for line in ports + fixed:
        cv2.line(blocked, *(np.int32(line) - origin), 1, 25)
    blocked = cv2.dilate(blocked & road, np.ones((11, 11), np.uint8))
    bounds = (roi[1].start, roi[0].start, roi[1].stop, roi[0].stop)
    rgb = np.asarray(image.crop(bounds).convert("RGB"))
    t = np.arange(-int(width / 2), length + int(width / 2))
    rooms, tinted, paper = support
    for a, b in (box[:2], box[2:]):
        u = (b - a) / length
        n = np.array([-u[1], u[0]])
        starts = (a - origin) + t[:, None] * u
        grid = np.float32(
            starts[:, None] + np.array([-56, -32, 0, width / 2, width + 12])[:, None] * n
        )
        hit = cv2.remap(road, grid, None, cv2.INTER_NEAREST) != 0
        exposed = hit[:, :-1].all(1) & ~hit[:, -1]
        if exposed.mean() < 0.5:
            continue
        points = _fit_stroke(rgb, starts, n, exposed)
        if points is None:
            continue
        # A coarse room supplies direction, never endpoints. Stop at a gap,
        # a junction or another decision. Test the exact delta again at commit.
        off = np.arange(0, width + 14, _STEP)
        body = np.float32(points[:, None] + off[:, None] * n)
        occupied = cv2.remap(road, body, None, cv2.INTER_NEAREST) != 0
        safe = ~cv2.remap(blocked, body, None, cv2.INTER_NEAREST).any(1)
        # A ray must leave the mask exactly once. A second road beyond a
        # narrow gap cannot be part of the proposed change.
        safe &= ~occupied[:, -1] & occupied[:, 0]
        safe &= ~(occupied[:, 1:] & ~occupied[:, :-1]).any(1)
        # A transverse partition can hide one margin. It must be as dark as
        # the observed ink. Only two-sided hits count towards the 94% quorum.
        ink, dark = _ink_samples(rgb, points, n)
        if ink.mean() < 0.5:
            continue
        stroke = ink | (dark < np.median(dark[ink]) + 36)
        stations = np.flatnonzero(safe & exposed & stroke)
        if len(stations) < 0.85 * length:
            continue
        # Permit at most three missing ink samples and no protected sample.
        split = (np.diff(stations) > 4) | (np.diff(np.cumsum(~safe)[stations]) > 0)
        run = max(np.split(stations, np.flatnonzero(split) + 1), key=len)
        lo, hi = run[0], run[-1]
        paired = int(ink[run].sum())
        if paired < max(0.85 * length, 0.94 * (hi - lo + 1)):
            continue
        span = slice(lo, hi + 1)
        # Recheck BOTH sides of the recovered wall, including newly reached
        # ends. No extrapolation from two buildings across a paper driveway.
        scale = np.array(rooms.shape[::-1]) / image.size
        query = np.float32((body[span] + origin + 0.5) * scale - 0.5)
        inside = cv2.remap(rooms & tinted, query, None, cv2.INTER_NEAREST)
        # Rows have native resolution, columns are sampled every _STEP pixels.
        join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 6 * _STEP + 1))
        verified = cv2.dilate(inside, join)
        overlap = (verified * occupied[span]).sum(1) / occupied[span].sum(1)
        if overlap.mean() < 0.80 or overlap.min() < 0.50:
            continue
        strip = np.float32(points[span, None] + np.arange(-52, -16, 3)[:, None] * n)
        lab = cv2.cvtColor(cv2.remap(rgb, strip, None, cv2.INTER_LINEAR), cv2.COLOR_RGB2LAB)
        street = np.linalg.norm(lab[:, :, 1:] - paper[1:], axis=2) < 7
        if street.mean() < 0.85 or np.mean(lab[:, :, 0] >= paper[0] - 32) < 0.60:
            continue
        ends = points[[lo, hi]] + origin
        polygon = np.rint(np.vstack([ends, ends[::-1] + (width + 12) * n])).astype(int).tolist()
        return (
            polygon,
            other,
            dict(
                ink_samples=paired,
                span_px=int(hi - lo + 1),
                room_fraction=round(float(overlap.mean()), 3),
            ),
        )


def inspect(
    image,
    mask,
    inventory,
    protected=(),
    check=lambda: None,
    *,
    advisory=False,
    align=False,
    held=(),
):
    """Only commit independent evidence on complete jobs. Never re-vote an edit."""
    if (
        mask.dtype != np.uint8
        or mask.shape != image.size[::-1]
        or np.any((mask != 0) & (mask != 255))
    ):
        raise ValueError("Misaligned material check")
    if min(mask.shape) < 256 or not mask[1::3, 1::3].any():
        return mask, []
    roads = inventory["roads"]
    prior, crossings = list(protected), list(topology.decks(roads))
    held = list(held)
    guards = prior + crossings + held
    ports = list(topology.protected_ports(roads))
    records = []
    limit = int(cv2.countNonZero(mask) * 0.08)
    result = mask
    for face, support, witness in _faces(image, mask, check, ports):
        check()
        if result is mask and not advisory:
            result = mask.copy()
        edit = PolygonEdit("remove", "closed_ink", face["polygon"])
        aligned = (
            _aligned_bank(image, mask, face, support, roads, guards, ports)
            if align and not advisory and support is not None
            else None
        )
        outcome, count = None, 0
        if aligned:
            check()
            polygon, other, evidence = aligned
            candidate = PolygonEdit("remove", "solid_wall", polygon)
            eligible, _ = _commit(
                result, edit, [], guards, limit, baseline=mask, ports=ports, write=False
            )
            include = eligible == "eligible"
            outcome, count = _commit(
                result,
                candidate,
                [],
                guards + other,
                limit,
                baseline=mask,
                ports=ports,
                seed=edit if include else None,
            )
            if outcome == "applied":
                face = dict(
                    face,
                    seed=face["polygon"],
                    polygon=polygon,
                    alignment=evidence,
                    includes_seed=include,
                )
            else:
                face = dict(face, alignment_veto=outcome)
        if outcome != "applied":
            outcome, count = _commit(
                result, edit, [], guards, limit, baseline=mask, ports=ports, write=not advisory
            )
        if outcome == "deck" and held and align and not advisory:
            roi, origin = _window(edit.polygon, result.shape)
            delta = footprint(edit, result[roi], origin)
            if not _overlaps(delta, origin, prior + crossings):
                check()
                reduced = _unblocked(edit, mask, held, witness)
                if reduced:
                    subset, evidence = reduced
                    state, amount = _commit(
                        result, subset, [], guards, limit, baseline=mask, ports=ports
                    )
                    if state == "applied":
                        outcome, count = state, amount
                        face = dict(
                            evidence, polygon=subset.polygon, partitioned_from=face["polygon"]
                        )
        if advisory and outcome == "eligible":
            outcome, count = "review", 0
        limit -= count
        record = dict(face, action="remove", outcome=outcome, pixels=count)
        if outcome == "deck":
            # The commit veto combines two protection sets. Identify the
            # actual collision on the proposed change, never on its box.
            roi, origin = _window(edit.polygon, result.shape)
            delta = footprint(edit, result[roi], origin)
            record["protected_by"] = [
                name
                for name, polygons in (("prior_polygon", prior + held), ("crossing", crossings))
                if polygons and _overlaps(delta, origin, polygons)
            ]
        records.append(record)
        if len(records) >= 6:
            break
    vetoes = [e["polygon"] for e in inventory.get("exclusions", ())]
    for item in _ribbons(image, mask, inventory, check):
        if len(records) >= 8:
            break
        # Do not present a duplicate or revive an explicit exclusion.
        window = _window(item["polygon"], mask.shape)
        if not window:
            continue
        roi, origin = window
        region = np.zeros(mask[roi].shape, np.uint8)
        cv2.fillPoly(region, [np.int32(item["polygon"]) - origin], 255)
        if not _overlaps(region, origin, vetoes):
            records.append(item)
            vetoes.append(item["polygon"])
    return result, records


def _ribbons(image, mask, inventory, check):
    """Follow two solid banks across a reported gap, including a change of direction.

    A long, clean corridor can also be a private drive, railway, or canal. It is
    a review overlay only. Never extrapolate from the tip into unseen paper.
    """
    boxes = [issue["box"] for issue in inventory.get("unresolved", ()) if issue.get("box")]
    windows = set()
    for x, y, u, v in boxes:
        span, short = max(u - x, v - y), min(u - x, v - y)
        if span < max(640, 2 * short) or short < 32:
            continue
        pad = min(short // 2, 320)
        box = (
            max(x - pad, 0),
            max(y - pad, 0),
            min(u + pad, image.width),
            min(v + pad, image.height),
        )
        if (box[2] - box[0]) * (box[3] - box[1]) <= 5_000_000:
            windows.add((span, box, u - x < v - y, (x, y, u, v)))
    for span, box, transpose, hint in sorted(windows, reverse=True)[:6]:
        check()
        left, top, right, bottom = box
        lab = cv2.cvtColor(np.asarray(image.crop(box).convert("RGB")), cv2.COLOR_RGB2LAB)
        road = mask[top:bottom, left:right]
        if transpose:
            lab, road = lab.transpose(1, 0, 2), road.T
        light = lab[:, :, 0]
        paper = np.median(lab[::5, ::5], axis=(0, 1))
        ridge = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
        ink = np.uint8((ridge >= 42) & (light < paper[0] - 38))
        walls = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - walls, connectivity=4)
        candidates = []
        for i in np.flatnonzero((stats[:, 2] >= span * 0.4) & (stats[:, 4] >= 20_000)):
            if i == 0:
                continue
            x, y, w, h, _ = stats[i].tolist()
            sl = np.s_[y : y + h, x : x + w]
            part = labels[sl] == i
            if (road[sl][part] != 0).mean() > 0.10:
                continue
            upper = part.argmax(0) + y
            lower = y + h - 1 - part[::-1].argmax(0)
            widths = lower - upper + 1
            typical = np.median(widths)
            if not 48 <= typical <= 480 or w < 8 * typical:
                continue
            # Stop before the first lost bank, service yard or transverse break.
            good = (
                (upper > 2)
                & (lower < road.shape[0] - 3)
                & (widths >= 0.58 * typical)
                & (widths <= 1.7 * typical)
            )
            ends = np.flatnonzero(np.diff(np.r_[False, good, False]))
            if not ends.size:
                continue
            a, b = max(ends.reshape(-1, 2), key=lambda run: run[1] - run[0])
            if b - a < max(8 * typical, 0.40 * span):
                continue
            index = np.arange(x + a, x + b)
            banks = [upper[a:b], lower[a:b]]
            if any(
                ink[bank[:, None] + sign * np.arange(1, 4), index[:, None]].any(1).mean() < 0.90
                for sign, bank in zip([-1, 1], banks, strict=True)
            ):
                continue
            ys, xs = np.nonzero(part[:, a:b])
            actual = lab[y + ys, x + a + xs, 1:].astype(np.float32)
            if (np.linalg.norm(actual - np.float32(paper[1:]), axis=1) >= 7).mean() > 0.05:
                continue
            pair = [np.column_stack([index, q]).astype(np.int32) for q in banks]
            ring = cv2.approxPolyDP(
                np.vstack([pair[0], pair[1][::-1]]), max(2, typical * 0.06), True
            ).reshape(-1, 2)
            if not 4 <= len(ring) <= 48:
                continue
            area = np.zeros_like(road, order="C")
            cv2.fillPoly(area, [ring], 1)
            hit = area != 0
            if (labels[hit] != i).mean() > 0.16 or (road[hit] != 0).mean() > 0.03:
                continue
            native = (ring[:, ::-1] if transpose else ring) + [left, top]
            x0, y0, x1, y1 = hint
            covered = (area.T if transpose else area)[y0 - top : y1 - top, x0 - left : x1 - left]
            if cv2.countNonZero(covered) < 0.25 * cv2.countNonZero(area):
                continue
            candidates.append(
                dict(
                    polygon=native.tolist(),
                    action="add",
                    outcome="review",
                    pixels=0,
                    estimated_px=int(hit.sum()),
                    width_px=round(float(typical)),
                )
            )
        if candidates:
            yield max(candidates, key=lambda q: q["estimated_px"])


def review_alert(finding, size):
    from .render import alert, padded_box

    ring = finding["polygon"]
    extent = ring + finding.get("seed", []) + finding.get("partitioned_from", [])
    box = padded_box(extent, size)
    if finding["outcome"] == "applied":
        if "partitioned_from" in finding or (
            "alignment" in finding and not finding.get("includes_seed")
        ):
            return alert(
                "escalation",
                "Only part of this frontage was cleared. Inspect the remaining area and check for a break in the street.",
                box,
            )
        return alert(
            "boundary",
            "Street paint removed inside adjoining closed rooms. Check the two ends of the cut and the nearest junction.",
            box,
        )
    if finding["action"] == "add":
        text = "Possible missing street between two solid banks. Check both ends, access and crossings. The outlined area has not been added."
    elif finding.get("protected_by") == ["prior_polygon"]:
        text = (
            "The proposed building cut overlaps an earlier edit or candidate. "
            "Compare both outlines and check street continuity. No removal was made."
        )
    elif "crossing" in finding.get("protected_by", ()):
        text = "The proposed building cut intersects a protected crossing. "
        if "prior_polygon" in finding["protected_by"]:
            text += "An earlier edit or candidate also overlaps. "
        text += "Verify its level and street continuity. No removal was made."
    else:
        text = "Street paint may cover adjoining closed rooms. Check the outline and preserve any elevated crossing. No removal was made."
    return alert("escalation", text, box, suggestion=ring)
