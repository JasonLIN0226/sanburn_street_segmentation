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
        return contour
    axis = edges[np.argmax(lengths)] / lengths.max()
    inner = pts.mean(axis=0)
    along = (lengths.max() - lengths.min()) / 2
    strip = np.zeros((h, w), np.uint8)
    cv2.drawContours(strip, [contour], 0, 1, cv2.FILLED, offset=(-x, -y))
    dy, dx = np.ogrid[y : y + h, x : x + w]
    strip[np.abs((dx - inner[0]) * axis[0] + (dy - inner[1]) * axis[1]) > along] = 0
    trimmed = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))[0]
    return trimmed[0] if len(trimmed) == 1 else None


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
        sl = np.s_[y : y + h, x : x + w]
        contour = _interior(contour, x, y, w, h)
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
        patch = np.zeros((h, w), np.uint8)
        cv2.fillPoly(patch, [poly - np.int32([x, y])], 1)
        patch &= np.uint8(road[sl])
        area = cv2.countNonZero(patch)
        if area < 1800:
            continue
        depth = cv2.distanceTransform(np.pad(patch, 1), cv2.DIST_L2, 5).max()
        if depth < 10:
            continue
        hit = patch != 0
        cover = float(filled[sl][hit].mean())
        paint = float(tinted[sl][hit].mean())
        if cover < 0.64 or paint < 0.72:
            continue
        # Keep any substantial island of unprinted paper, including a courtyard.
        unknown = patch & (1 - cv2.dilate(filled[sl], _JOIN)) & np.uint8(~tinted[sl])
        if cv2.distanceTransform(np.pad(unknown, 1), cv2.DIST_L2, 5).max() > 7:
            continue
        _, counts = np.unique(labels[sl][hit & (filled[sl] != 0)], return_counts=True)
        faces = int((counts >= max(100, 0.025 * area)).sum())
        if faces < 2:
            continue
        native = np.rint((poly + 0.5) * np.array(image.size) / size - 0.5).astype(int)
        yield dict(
            polygon=native.tolist(),
            cells=faces,
            paint=round(paint, 3),
            fill=round(cover, 3),
            depth_px=round(float(depth) * _STEP),
            estimated_px=area * _STEP**2,
        )


def inspect(image, mask, inventory, protected=(), check=lambda: None, *, advisory=False):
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
    guards = prior + crossings
    ports = list(topology.protected_ports(roads))
    records = []
    limit = int(cv2.countNonZero(mask) * 0.08)
    result = mask
    for face in _faces(image, mask, check, ports):
        check()
        if result is mask and not advisory:
            result = mask.copy()
        edit = PolygonEdit("remove", "closed_ink", face["polygon"])
        outcome, count = _commit(
            result, edit, [], guards, limit, baseline=mask, ports=ports, write=not advisory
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
                for name, polygons in (("prior_polygon", prior), ("crossing", crossings))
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
    box = padded_box(ring, size)
    if finding["outcome"] == "applied":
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
