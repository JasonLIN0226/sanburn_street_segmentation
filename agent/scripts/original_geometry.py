"""Opt-in, sheet-local coordinate recall for the original Initial runner.

Only displayed tile notes and source.png are indexed. Ink indicates where to
recheck a proposal. The module cannot write geometry or classify a street.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np
from PIL import Image

PAIR = re.compile(r"(?:\(\s*(\d{1,6})\s*,\s*(\d{1,6})\s*\)|\[\s*(\d{1,6})\s*,\s*(\d{1,6})\s*\])")
ACK = "All tile notes saved. Inspect any needed native detail, then submit roads."
REMINDER = (
    "Unordered native xy from your own displayed survey, near printed lines. "
    "Reuse if the SAME bank is confirmed. Check bends and the opposite side in these pixels. "
    "Different streets, rails or walls can share a tile. Do not join the list. "
    "Correct survey errors when finer evidence disagrees."
)
RECHECK = (
    "Not built yet. One same-sheet coordinate check. An edge has little continuous ink "
    "and a nearby point from your own survey would follow much more ink from the same pivot. "
    "Counts are supported sections out of 16, not street labels. Compare BOTH banks and "
    "the turn against the original. Inspect the suggested native box with view_source_details "
    "if needed. Keep a justified gap or cap, or correct the affected geometry including "
    "its fixed indices. Preserve other supported geometry. Resubmit the complete inventory "
    "via submit_roads even if unchanged. No coordinates were edited."
)
Point = tuple[int, int]


def inside(p, box):
    x, y = p
    return box[0] <= x < box[2] and box[1] <= y < box[3]


@dataclass(frozen=True)
class Observation:
    tile: str
    roads: tuple[str, ...]
    points: tuple[Point, ...]


def observations(groups, notes):
    """Keep provenance. A tile's road list is a search scope, not point ownership."""
    for group in groups:
        for tile in group["tiles"]:
            note = notes[tile["id"]]
            if not note["roads"]:
                continue
            points = []
            for a, b, c, d in PAIR.findall(note["observation"]):
                p = (int(a or c), int(b or d))
                if inside(p, tile["native_box"]):
                    points.append(p)
            if points:
                yield Observation(tile["id"], tuple(note["roads"]), tuple(points))


def clear_side(ring, i, point, tolerance):
    """Veto a move onto a remote side, reversal, crossing or pinch.

    Only check the counterfactual here. Never return a modified polygon.
    """
    ring = ring[i:] + ring[:i]
    if any(math.dist(other, point) <= tolerance for other in ring[2:-1]):
        return False
    candidate = [point, *ring[1:]]
    # A neighboring corner can be the correct terminus of a bank.
    for j in (-1, 1):
        if math.dist(point, candidate[j]) <= tolerance:
            candidate.pop(j)
    if len(candidate) < 3:
        return False

    def area(r):
        return cv2.contourArea(np.asarray(r, np.float32), oriented=True)

    if area(candidate) * area(ring) <= 0:
        return False

    def side(a, b, c):
        u = b - a
        w = c - a
        return u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0]

    v = np.asarray(candidate, np.float64)
    # If the adjacent corner is actually across a narrow cap, the new
    # contour immediately doubles back along the other bank.
    u, w = v[1] - v[0], v[-1] - v[0]
    if u @ w >= 0.85 * np.linalg.norm(u) * np.linalg.norm(w):
        return False
    # Check the two new arms against all nonincident segments.
    for vertices in (v, np.vstack([v[0], v[:0:-1]])):
        a, b = vertices[:2]
        c, d = vertices[2:-1], vertices[3:]
        if np.any((side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0)):
            return False
    path = v[1:].astype(np.float32)
    return not any(
        abs(cv2.pointPolygonTest(path[k : k + 2], tuple(map(float, point)), True)) <= tolerance
        for k in range(len(path) - 1)
    )


class GeometryMemory:
    """One source, one survey and a bounded set of reminders."""

    def __init__(self, gray, entries):
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("need the native grayscale source")
        self.h, self.w = gray.shape
        self.ink = gray < 100
        self.entries = tuple(entries)
        self.band = max(2, round(0.001 * min(gray.shape)))
        self.long = 0.06 * min(gray.shape)
        self.recalled = set()
        self.ranks = {}
        self.points = defaultdict(set)
        for row in self.entries:
            for p in row.points:
                if inside(p, (0, 0, self.w, self.h)):
                    self.points[p].add(row.tile)
            # Only use adjacent pairs to rank reminders. Do not infer connectivity.
            for a, b in pairwise(row.points):
                if a not in self.points or b not in self.points or math.dist(a, b) < self.long:
                    continue
                support, bins = self.support(a, b)
                if support >= 0.80 and bins >= 12:
                    for p in (a, b):
                        if self.endpoint(p):
                            self.ranks[p] = max(self.ranks.get(p, (0, 0)), (bins, support))

    def endpoint(self, p):
        x, y = p
        r = 2 * self.band
        return self.ink[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].any()

    def support(self, a, b):
        """Probe the segment in 16 sections, excluding endpoint ink and solid fills."""
        v = np.subtract(b, a, dtype=float)
        normal = np.array([-v[1], v[0]]) / max(1.0, np.linalg.norm(v))
        core = a + np.linspace(0.06, 0.94, 256)[:, None] * v

        def sample(offsets):
            xy = np.rint(core[:, None] + normal * offsets[None, :, None]).astype(int)
            x, y = xy.transpose(2, 0, 1)
            valid = (0 <= x) & (x < self.w) & (0 <= y) & (y < self.h)
            return self.ink[y.clip(0, self.h - 1), x.clip(0, self.w - 1)] & valid

        hits = sample(np.arange(-self.band, self.band + 1)).any(axis=1)
        hits &= ~sample(np.array([-2, 2]) * self.band).all(axis=1)
        return float(hits.mean()), int((hits.reshape(16, 16).mean(axis=1) >= 0.60).sum())

    def recall(self, box):
        available = (p for p in self.ranks if p not in self.recalled and inside(p, box))
        best = sorted(available, key=lambda p: (self.ranks[p], p), reverse=True)
        result = best[: min(4, max(0, 40 - len(self.recalled)))]
        self.recalled.update(result)
        return sorted(result)

    def conflicts(self, body):
        """Look for alternatives in the current road's observed tiles only."""
        aliases = body.get("aliases", {})
        observed = defaultdict(dict)
        for row in self.entries:
            for key in row.roads:
                scope = observed[aliases.get(key, key)]
                for p in row.points:
                    if p in self.points:
                        scope.setdefault(p, row.tile)
        warnings = []
        for road in body["roads"]:
            pts = [tuple(q) for q in road["polygon"]]
            if len(pts) < 3 or not all(
                len(q) == 2
                and all(type(t) is int for t in q)
                and inside(q, (0, 0, self.w + 1, self.h + 1))
                for q in pts
            ):
                continue
            scope = observed[road["id"]]
            if not scope:
                continue
            for i, a in enumerate(pts):
                j = (i + 1) % len(pts)
                b = pts[j]
                length = math.dist(a, b)
                if length < self.long:
                    continue
                weak, low = self.support(a, b)
                if low > 5:
                    continue
                options = []
                for pivot, k in ((a, j), (b, i)):
                    old = pts[k]
                    for p, tile in scope.items():
                        if math.dist(p, old) > 0.25 * length:
                            continue
                        dx, dy = p[0] - old[0], p[1] - old[1]
                        offset = abs((old[0] - pivot[0]) * dy - (old[1] - pivot[1]) * dx) / length
                        if offset < 4 * self.band or not self.endpoint(p):
                            continue
                        strong, high = self.support(pivot, p)
                        if (
                            high < 11
                            or strong - weak < 0.35
                            or not clear_side(pts, k, p, 2 * self.band)
                        ):
                            continue
                        options.append(
                            dict(
                                road=road["id"],
                                tile=tile,
                                vertex=k,
                                pivot=pivot,
                                submitted=old,
                                observed=p,
                                ink_sections=[low, high],
                                normal_px=round(offset),
                                native_box=self.detail(pivot, old, p),
                            )
                        )
                if len(options) == 1:
                    warnings.extend(options)
        warnings.sort(key=lambda x: (x["ink_sections"][0] - x["ink_sections"][1], -x["normal_px"]))
        return warnings

    def detail(self, pivot, old, p):
        padding = 24 * self.band
        xs, ys = zip(pivot, old, p, strict=True)
        return [
            max(0, min(xs) - padding),
            max(0, min(ys) - padding),
            min(self.w, max(xs) + padding + 1),
            min(self.h, max(ys) + padding + 1),
        ]


def from_case(case):
    """Read only the original validator's batch receipts in this fresh case."""
    groups = json.loads((case / "source_batches.json").read_text())
    notes = {}
    for group in groups:
        path = case / f"draft_batch_{group['batch']}.json"
        notes.update(json.loads(path.read_text()))
    with Image.open(case / "source.png") as native:
        return GeometryMemory(np.asarray(native.convert("L")), observations(groups, notes))


def install(runner):
    """Attach once after setup. No state survives into the next independent case."""
    case = runner.CASE
    previous = runner.execute_tool_call
    memory = None
    asked = False
    journal = []

    def record(**event):
        journal.append(event)
        runner.save(case / "geometry_memory.json", journal)

    def tool(call, sequence):
        nonlocal memory, asked
        if runner.CASE != case:
            raise RuntimeError("create fresh memory for each case")
        kind = call["name"]
        if kind == "submit_roads" and memory is not None:
            try:
                warnings = memory.conflicts(json.loads(call["arguments"]))
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                # No attempt to repair a malformed submission. Use the original validator.
                warnings = []
            query = warnings[:3] if not asked else []
            record(step=sequence, action="submit", conflicts=warnings, returned=len(query))
            if query:
                asked = True
                return {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps({"coordinate_check": RECHECK, "check": query}),
                }
        receipt = previous(call, sequence)
        output = receipt["output"]
        if kind == "record_source_batch" and isinstance(output, list):
            # Intermediate batches can be rewritten. Only trust a complete survey.
            memory = None
        if (
            kind == "record_source_batch"
            and isinstance(output, str)
            and json.loads(output) == {"message": ACK}
        ):
            memory = from_case(case)
            record(
                step=sequence,
                action="survey",
                anchors=len(memory.points),
                supported=len(memory.ranks),
            )
        if kind == "view_source_details" and memory is not None and isinstance(output, list):
            manifest = json.loads(output[0]["text"])
            log = []
            for tile in manifest["tiles"]:
                points = memory.recall(tile["box"])
                if points:
                    tile["survey_xy"] = points
                    log.extend(
                        dict(xy=p, box=tile["box"], tiles=sorted(memory.points[p])) for p in points
                    )
            if log:
                if not any(entry["action"] == "recall" for entry in journal):
                    manifest["coordinate_note"] = REMINDER
                record(step=sequence, action="recall", points=log)
                head = {**output[0], "text": json.dumps(manifest)}
                receipt = {**receipt, "output": [head, *output[1:]]}
        return receipt

    runner.execute_tool_call = tool
    return previous
