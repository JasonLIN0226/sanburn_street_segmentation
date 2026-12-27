"""Search for unexplained corridors using the scan and the current draft only."""

import cv2
import numpy as np

SCALE = 3


def _pairs(ink):
    """Yield the overlapping interval of near-parallel dark segments."""
    lines = cv2.HoughLinesP(ink, 1, np.pi / 720, 47, minLineLength=52, maxLineGap=5)
    if lines is None:
        return
    edges = lines.reshape(-1, 2, 2).astype(float)
    delta = edges[:, 1] - edges[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    order = np.argsort(-lengths)[:700]
    starts, ends = edges[order, 0], edges[order, 1]
    unit = delta[order] / lengths[order, None]
    for i, (start, direction, length) in enumerate(zip(starts, unit, lengths[order], strict=True)):
        aligned = np.flatnonzero(abs(unit[i + 1 :] @ direction) > 0.9993) + i + 1
        if not len(aligned):
            continue
        normal = np.array([-direction[1], direction[0]])
        a, b = starts[aligned] - start, ends[aligned] - start
        u, v = a @ direction, b @ direction
        left = np.maximum(np.minimum(u, v), 0)
        right = np.minimum(np.maximum(u, v), length)
        sep = ((a + b) * 0.5) @ normal
        valid = np.flatnonzero(
            (abs(sep) >= 10) & (abs(sep) <= 142) & (right - left >= np.maximum(42, abs(sep) * 1.25))
        )
        for j in valid:
            slope = ((b[j] - a[j]) @ normal) / (v[j] - u[j])
            gap = a[j] @ normal + slope * (left[j] - u[j])
            yield start + direction * left[j], direction, normal, gap, slope, right[j] - left[j]


def _candidate(pair, fields):
    road, stroke, paint, obstacles, chroma, ink = fields
    start, along, across, gap, slope, length = pair
    steps = np.arange(-115, length + 116, 2)
    left = start + steps[:, None] * along
    right = left + (gap + slope * steps)[:, None] * across
    mid = (left + right) * 0.5
    h, w = road.shape
    xx, yy = np.rint(mid[len(steps) // 2]).astype(int)
    if not (0 <= xx < w and 0 <= yy < h) or road[yy, xx] or paint[yy, xx]:
        return
    offsets = np.linspace(0.12, 0.88, 9)
    grid = left[:, None] + (right - left)[:, None] * offsets[:, None]
    x, y = np.rint(grid).astype(int).transpose(2, 0, 1)
    inside = ((x >= 0) & (y >= 0) & (x < w) & (y < h)).all(1)
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    reach = (road[y, x].mean(1) > 0.67) & inside
    low = np.flatnonzero(reach & (steps < length / 2))
    high = np.flatnonzero(reach & (steps > length / 2))
    if not (low.size or high.size):
        return
    a = int(low[-1]) if len(low) else int(np.searchsorted(steps, 0))
    b = int(high[0]) if len(high) else int(np.searchsorted(steps, length))
    if b - a < 22 or (b - a) * 2 < abs(gap) * 1.4 or not inside[a:b].all():
        return
    both = bool(len(low) and len(high))
    if abs(slope * (steps[b] - steps[a])) > 0.24 * abs(gap):
        return
    cross = (slice(a + 1, b), slice(None))
    ys, xs = y[cross], x[cross]
    if road[ys, xs].mean() > 0.12 or paint[ys, xs].mean() > 0.12:
        return

    def support(p):
        u, v = np.rint(p[a:b]).astype(int).T
        return stroke[v.clip(0, h - 1), u.clip(0, w - 1)]

    weak = min(support(left).mean(), support(right).mean())
    if weak < 0.62:
        return

    # A row of internal partitions can present two strong parallel strokes.
    # Look for block faces on the outside, and a pale lane clear of crosswalls.
    def frontage(edge, other):
        d = edge - other
        unit = d / np.maximum(1, np.linalg.norm(d, axis=1)[:, None])
        pts = edge[a:b, None] + unit[a:b, None] * np.arange(4, 15, 2)[:, None]
        u, v = np.rint(pts).astype(int).transpose(2, 0, 1)
        if not ((u >= 0) & (u < w) & (v >= 0) & (v < h)).all():
            return 0.0
        return float((chroma[v, u] > 6).mean())

    face = min(frontage(left, right), frontage(right, left))
    barrier = bool(np.any(ink[ys, xs].mean(1) > 0.85))
    blocked = obstacles[ys, xs].any()
    tips = np.array([left[a], left[b], right[b], right[a]])
    center = tuple(np.rint(mid[(a + b) // 2] * SCALE + 1).astype(int).tolist())
    return dict(
        at=center,
        banks=np.int32(np.rint(tips * SCALE + 1)).tolist(),
        support=round(float(weak), 3),
        through=both,
        blocked=bool(blocked),
        face=round(face, 3),
        barrier=barrier,
        tint=round(float(paint[ys, xs].mean()), 3),
        length=(b - a) * 2 * SCALE,
        width=round(abs(gap) * SCALE),
    )


def passages(image, mask, inventory, check=lambda: None):
    """Look for mapped approaches absent from the draft, including unnamed lanes."""
    if not mask.any():
        return []
    h, w = mask.shape
    if min(h, w) < 180:
        return []
    shape = (w // SCALE, h // SCALE)
    rgb = cv2.resize(
        np.asarray(image if image.mode == "RGB" else image.convert("RGB"))[
            : shape[1] * SCALE, : shape[0] * SCALE
        ],
        shape,
        interpolation=cv2.INTER_AREA,
    )
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0]
    road = mask[1 : shape[1] * SCALE : SCALE, 1 : shape[0] * SCALE : SCALE] != 0
    if road.sum() < 100:
        return []
    outside = np.zeros_like(light)
    for e in inventory.get("exclusions", []):
        cv2.fillPoly(outside, [np.int32(e["polygon"]) // SCALE], 1)
    paper = np.median(lab[road & (light >= np.median(light[road]))], axis=0)
    dist = np.linalg.norm(lab[:, :, 1:].astype(np.float32) - paper[1:].astype(np.float32), axis=2)
    paint = cv2.blur(np.float32((dist > 9) & (light > 70)), (5, 5)) > 0.52
    ink = cv2.compare(cv2.subtract(cv2.blur(light, (11, 11)), light), 20, cv2.CMP_GT)
    # Local contrast proposes lines. Only a narrow dark trough can verify
    # a bank, since a plain paper-to-paint transition also has contrast.
    trough = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    stroke = cv2.dilate(ink & cv2.compare(trough, 17, cv2.CMP_GT), np.ones((5, 5), np.uint8)) != 0
    ridges = cv2.dilate(ink, np.ones((3, 3), np.uint8)) != 0
    findings = []
    for i, pair in enumerate(_pairs(ink)):
        if i % 100 == 0:
            check()
        if i >= 5000:
            break
        q = _candidate(pair, (road, stroke, paint, outside, dist, ridges))
        if q is not None:
            findings.append(q)

    def priority(q):
        return (
            confirmed(q),
            q["face"] > 0.35 and not q["barrier"],
            q["through"],
            q["support"] * min(1800, q["length"]) * (1 - q["tint"]),
        )

    selected = []
    for q in sorted(findings, key=priority, reverse=True):
        if any(np.linalg.norm(np.subtract(q["at"], p["at"])) < 360 for p in selected):
            continue
        selected.append(q)
        if len(selected) == 5:
            break
    return selected


def confirmed(q):
    return bool(
        q["through"]
        and not q["barrier"]
        and not q["blocked"]
        and q["support"] >= 0.82
        and q["face"] >= 0.4
        and q["tint"] <= 0.035
        and q["length"] >= 2.5 * q["width"]
    )


def _contact(road, origin, a, b):
    cap = np.zeros_like(road)
    cv2.line(cap, a - origin, b - origin, 255, 3)
    return cv2.countNonZero(road & cap) >= 0.45 * cv2.countNonZero(cap)


def connect(image, mask, inventory, check=lambda: None, *, strict=False):
    """Only add an unbroken strip between two observed mouths. Respect all exclusions."""
    suggestions = passages(image, mask, inventory, check)
    accepted = []
    out = mask
    limit = cv2.countNonZero(mask) * 0.1
    for q in suggestions:
        if not confirmed(q):
            continue
        corners = np.int32(q["banks"])
        if not cv2.isContourConvex(corners):
            continue
        x, y, w, h = cv2.boundingRect(corners)
        if x < 0 or y < 0 or x + w > mask.shape[1] or y + h > mask.shape[0]:
            continue
        origin = np.int32([x, y])
        region = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(region, corners - origin, 255)
        n = cv2.countNonZero(region)
        if n > limit or n < 1024:
            continue
        forbidden = np.zeros_like(region)
        for e in inventory.get("exclusions", []):
            cv2.fillPoly(forbidden, [np.int32(e["polygon"]) - origin], 255)
        if (region & forbidden).any():
            continue
        roi = np.s_[y : y + h, x : x + w]
        cells = cv2.countNonZero(region & mask[roi])
        if not cells or cv2.countNonZero(region & out[roi]) > 0.14 * n:
            continue

        # Require both caps to touch the original mask at native resolution.
        a, b, c, d = corners
        if not _contact(mask[roi], origin, a, d) or not _contact(mask[roi], origin, b, c):
            continue
        if strict:
            from .stencil import _overlaps, _window
            from .topology import NEIGHBORS, decks, join

            win = _window(q["banks"], mask.shape)
            if not win:
                continue
            window, offset = win
            trial = out[window].copy()
            cv2.fillConvexPoly(trial, corners - offset, 255)
            contact = cv2.dilate(trial ^ out[window], NEIGHBORS)
            deck_overlap = _overlaps(contact, offset, decks(inventory["roads"]))
            reason = "deck" if deck_overlap else join(out[window], trial, [[a, d], [b, c]], offset)
            if reason:
                q["held"] = reason
                continue
        if not accepted:
            out = mask.copy()
        out[roi] |= region
        accepted.append(q)
        if len(accepted) == 2:
            break
    return out, accepted, suggestions
