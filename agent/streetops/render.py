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


def snap(gray, a, b, radius, weight):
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


def render(image: Image.Image, inventory: dict, check=lambda: None):
    """Return an 8-bit mask, review prompts and an inventory of road evidence."""
    check()
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    cv2.GaussianBlur(gray, (3, 3), 0.6, dst=gray)
    mask = np.zeros(gray.shape, np.uint8)
    roads = []
    weak = []

    def polygon(item, weight):
        vertices = item["polygon"]
        edges = []
        fixed = set(item.get("fixed_edges", []))
        for i, a in enumerate(vertices):
            b = vertices[(i + 1) % len(vertices)]
            if i in fixed:
                edge = np.array([a, b], np.int32)
            else:
                edge, unsupported = snap(gray, a, b, item["radius"], weight)
                length = math.dist(a, b)
                if "id" in item and length >= 200 and unsupported >= 0.6:
                    weak.append((length * unsupported, item["id"], a, b, unsupported))
            edges.append(edge)
        return np.concatenate(edges)

    for road in inventory["roads"]:
        check()
        poly = polygon(road, 0.022)
        cv2.fillPoly(mask, [poly], 255)
        roads.append(
            {key: road[key] for key in ("id", "name", "evidence", "continuation", "exits")}
            | {"box": padded_box(road["polygon"], image.size, 48)}
        )
    junctions = possible_junction_gaps(mask, gray, inventory["roads"], inventory["exclusions"])
    for item in inventory["exclusions"]:
        check()
        cv2.fillPoly(mask, [polygon(item, 0.035)], 0)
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
