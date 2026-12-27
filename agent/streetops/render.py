"""Deterministic Sanborn renderer, adapted from the MIT-licensed upstream at f74d710.

Implements the production path used by submit_roads. Does not interpret arbitrary scripts,
commands, cached pickles, expressions or paths supplied by a model.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from .junctions import possible_junction_gaps


def path(cost):
    """Minimum ink + displacement cost, lateral motion at most 1 px per step.

    Preallocate candidates; preserve upstream tie order (lower, same, higher).
    """
    n, k = cost.shape
    back = np.empty((n, k), np.int8)
    prev = cost[0].copy()
    c = np.empty((3, k), np.float64)
    c[0, 0] = c[2, -1] = np.inf
    indices = np.arange(k)
    for t in range(1, n):
        np.add(prev[:-1], 0.18, out=c[0, 1:])
        c[1] = prev
        np.add(prev[1:], 0.18, out=c[2, :-1])
        par = c.argmin(axis=0)
        back[t] = par - 1
        prev = c[par, indices] + cost[t]
    p = np.empty(n, np.int32)
    p[-1] = prev.argmin()
    for i in range(n - 1, 0, -1):
        p[i - 1] = int(p[i]) + int(back[i, p[i]])
    return p


def follow_print(ink, off, weight, baseline):
    """Relax the distance prior only for a continuous, anchored stroke in the same band."""
    n = len(ink)
    if n < 48 or not 4 <= off[-1] <= 16:
        return baseline
    # Local contrast also works for faint strokes on discolored paper. Require
    # visual support in every part of the proposed bank, not just near text.
    row = np.arange(n)
    threshold = ink.max(axis=1) - 24 / 255
    supported = ink[row, baseline] <= threshold
    if supported.mean() > 0.92 or (ink.min(axis=1) <= threshold).mean() < 0.9:
        return baseline
    candidate = path(ink + 0.25 * weight * np.abs(off)[None, :])
    printed = ink[row, candidate] <= threshold
    if printed.mean() < max(0.9, supported.mean() + 0.08):
        return baseline
    # Reject isolated fragments, parallel markings and switches away from
    # an already supported bank. Both tips must agree with the proposed stroke.
    if any(section.mean() < 0.75 for section in np.array_split(printed, 8)):
        return baseline
    tips = np.r_[0:6, n - 6 : n]
    if np.any(np.abs(off[candidate[tips]]) > 3):
        return baseline
    if np.any(supported & (np.abs(candidate - baseline) > 2)):
        return baseline
    return candidate


def snap(gray, a, b, radius, weight, *, trace=False, stats=None):
    a = np.asarray(a, np.float64)
    delta = np.asarray(b, np.float64) - a
    n = max(2, int(np.linalg.norm(delta)) + 1)
    pts = a + np.linspace(0, 1, n)[:, None] * delta
    normal = np.array([-delta[1], delta[0]]) / max(np.linalg.norm(delta), 1)
    off = np.arange(-radius, radius + 1)
    xy = pts[:, None, :] + off[None, :, None] * normal
    xx = np.clip(np.rint(xy[:, :, 0]).astype(int), 0, gray.shape[1] - 1)
    yy = np.clip(np.rint(xy[:, :, 1]).astype(int), 0, gray.shape[0] - 1)
    ink = gray[yy, xx].astype(float) / 255
    ix = path(ink + weight * np.abs(off)[None, :])
    if trace:
        selected = follow_print(ink, off, weight, ix)
        if stats is not None:
            stats["checked"] += 1
            stats["changed"] += int(selected is not ix)
        ix = selected
    out = pts + off[ix, None] * normal
    k = min(16, n // 3)
    if k:
        t = np.linspace(0, 1, k)[:, None]
        out[:k] = pts[:k] * (1 - t) + out[:k] * t
        out[-k:] = out[-k:] * (1 - t) + pts[-k:] * t
    unsupported = float((ink[np.arange(n), ix] > 0.65).mean())
    return np.rint(out).astype(np.int32), unsupported


def padded_box(points, size, pad=132):
    x, y = zip(*points, strict=True)
    return [
        max(0, min(x) - pad),
        max(0, min(y) - pad),
        min(size[0], max(x) + pad + 1),
        min(size[1], max(y) + pad + 1),
    ]


def alert(kind, description, box=None, **kwargs):
    return dict(kind=kind, description=description, box=box, **kwargs)


def exit_alerts(roads, size):
    """Flag longitudinal segments mistaken for mouths, without moving any mask pixels."""
    result = []
    for road in roads:
        pts = np.asarray(road["polygon"], dtype=np.int32)
        typical = 2 * cv2.contourArea(pts) / max(1, cv2.arcLength(pts, True))
        if typical < 1:
            continue
        for item in road["exits"]:
            if not (ends := item.get("endpoints")):
                continue
            length = math.dist(*ends)
            if length > 2.5 * typical:
                result.append(
                    alert(
                        "exit",
                        f"{road['name']} · Check whether this {length:.0f} px exit follows one bank. The road width proxy is {typical:.0f} px.",
                        padded_box(ends, size),
                        label=road["id"],
                        exit_id=item["id"],
                        length_px=round(length, 2),
                        width_proxy_px=round(typical, 2),
                    )
                )
    return result


def _gray(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    cv2.GaussianBlur(gray, (3, 3), 0.6, dst=gray)
    return gray


def _fit(gray, item, weight, weak, trace_banks=False, trace_stats=None):
    vertices = item["polygon"]
    edges = []
    fixed = set(item.get("fixed_edges", []))
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)]
        if i in fixed:
            edge = np.array([a, b], np.int32)
        else:
            edge, unsupported = snap(
                gray,
                a,
                b,
                item["radius"],
                weight,
                trace=trace_banks and "id" in item,
                stats=trace_stats,
            )
            length = math.dist(a, b)
            if "id" in item and length >= 200 and unsupported >= 0.6:
                weak.append((length * unsupported, item["id"], a, b, unsupported))
        edges.append(edge)
    return np.concatenate(edges)


def exclusion_mask(image, item):
    """Render a single proposed cut using the same edge fit as the final inventory."""
    mask = np.zeros(image.size[::-1], np.uint8)
    cv2.fillPoly(mask, [_fit(_gray(image), item, 0.035, [])], 255)
    return mask


def render(
    image: Image.Image,
    inventory: dict,
    check=lambda: None,
    *,
    trace_banks=False,
    trace_stats=None,
    fitted_cuts=None,
    before_cuts=None,
):
    """Return an 8-bit mask, review prompts and an inventory of road evidence."""
    check()
    gray = _gray(image)
    mask = np.zeros(gray.shape, np.uint8)
    roads = []
    weak = []
    if trace_stats is not None:
        trace_stats.update(checked=0, changed=0)

    for road in inventory["roads"]:
        check()
        poly = _fit(gray, road, 0.022, weak, trace_banks, trace_stats)
        cv2.fillPoly(mask, [poly], 255)
        roads.append(
            {key: road[key] for key in ("id", "name", "evidence", "continuation", "exits")}
            | {"box": padded_box(road["polygon"], image.size, 48)}
        )
        if tags := road.get("inferred_edges"):
            ring = road["polygon"]
            roads[-1]["inferences"] = [
                {
                    "via": tag["via"],
                    "from": ring[tag["index"]],
                    "to": ring[(tag["index"] + 1) % len(ring)],
                }
                for tag in tags
            ]
    junctions = possible_junction_gaps(mask, gray, inventory["roads"], inventory["exclusions"])
    if before_cuts is not None and inventory["exclusions"]:
        before_cuts.append(mask.copy())
    for item in inventory["exclusions"]:
        check()
        ring = _fit(gray, item, 0.035, weak)
        cv2.fillPoly(mask, [ring], 0)
        if fitted_cuts is not None:
            fitted_cuts.append(ring)
    alerts = [
        alert(
            "junction",
            " / ".join(j["roads"]),
            padded_box(j["native_triangle"], image.size),
            detail=j,
        )
        for j in junctions
    ]
    alerts.extend(
        alert("uncertain", i["evidence"], i["box"], label=i["id"]) for i in inventory["unresolved"]
    )
    alerts.extend(exit_alerts(inventory["roads"], image.size))
    if not mask.any():
        alerts.append(
            alert("empty", "No street pixels. Confirm the absence of streets on the source.")
        )
    if np.count_nonzero(mask) > mask.size * 0.65:
        alerts.append(
            alert("extent", "More than 65% of the scan is marked as street. Check for spill.")
        )
    # These locations prioritize human inspection; they are not calibrated error probabilities.
    for _, rid, a, b, value in sorted(weak, reverse=True)[:3]:
        alerts.append(
            alert("ink", rid, padded_box([a, b], image.size), unsupported=round(value, 3))
        )
    return mask, alerts, roads


def overlay(image, mask):
    """Tint in strips to avoid materializing a full-resolution float64 RGB working set."""
    rgb = np.array(image, copy=True)
    blue = np.array([20, 140, 240])
    for y in range(0, len(rgb), 256):
        part = rgb[y : y + 256]
        selected = mask[y : y + 256] > 0
        part[selected] = (part[selected] * 0.48 + blue * 0.52).astype(np.uint8)
    return Image.fromarray(rgb)


def apply_strokes(mask, strokes):
    if sum(len(s.points) for s in strokes) > 16000:
        raise ValueError("Too many brush points")
    out = mask.copy()
    for stroke in strokes:
        if any(not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]) for x, y in stroke.points):
            raise ValueError("Brush stroke outside image")
        color = 255 if stroke.mode == "paint" else 0
        for j, p in enumerate(stroke.points):
            if j:
                cv2.line(out, stroke.points[j - 1], p, color, 2 * stroke.radius)
            cv2.circle(out, p, stroke.radius, color, -1)
    if np.array_equal(mask, out):
        raise ValueError("The submitted brush strokes did not change any pixels")
    return out


def _simple_change(old, new, changed):
    """Reject orientation flips and contacts with non-neighbouring edges."""
    if cv2.contourArea(old, oriented=True) * cv2.contourArea(new, oriented=True) <= 0:
        return False
    a = new.astype(np.int64)
    b = np.roll(a, -1, axis=0)

    def side(u, v, t):
        delta = v - u
        rel = t - u
        return np.sign(delta[..., 0] * rel[..., 1] - delta[..., 1] * rel[..., 0])

    for i in changed:
        u, v = a[i], b[i]
        overlaps = np.all(
            (np.minimum(a, b) <= np.maximum(u, v)) & (np.maximum(a, b) >= np.minimum(u, v)), axis=1
        )
        overlaps[(i + np.arange(-1, 2)) % len(new)] = False
        if np.any(
            overlaps & (side(u, v, a) * side(u, v, b) <= 0) & (side(a, b, u) * side(a, b, v) <= 0)
        ):
            return False
    return True
