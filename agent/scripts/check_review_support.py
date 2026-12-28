"""Deterministic, scan-free regression probes for reopening and accepting street gaps."""

from __future__ import annotations

import json
from collections import Counter
from random import Random
from types import SimpleNamespace

import cv2
import numpy as np

from streetops.focus import STEP, _unexplained
from streetops.review_support import _check_paper

POSITIVE = ("street_gap", "corner", "lettering", "broken_frontage")
NEGATIVE = ("sealed", "island", "dashed", "blank", "spur", "cul_de_sac")


def scene(kind, seed):
    """Same placement, rotation, width and pen across matched alternatives."""
    if kind not in POSITIVE + NEGATIVE:
        raise ValueError("Unknown scene")
    rng = Random(seed)
    pen = rng.randint(3, 8)
    x, y = rng.randint(287, 337), rng.randint(272, 338)
    dx = rng.randint(85, 134)
    dy = rng.randint(39, 82)
    a, b, c, d = x - dx, y - dy, x + dx, y + dy
    rotation = cv2.getRotationMatrix2D((x, y), rng.uniform(-180, 180), 1)
    old = np.zeros((616, 640), np.uint8)
    addition = old.copy()
    lines = old.copy()
    cv2.rectangle(old, (a - 72, b), (a, d), 1, -1)
    cv2.rectangle(addition, (a, b), (c, d), 1, -1)
    if kind not in {"spur", "cul_de_sac"}:
        cv2.rectangle(old, (c, b), (c + 72, d), 1, -1)
    if kind == "corner":
        cv2.fillPoly(old, [np.int32([(a, d), (c, d), (c, b)])], 1)
    for p in (b, d):
        if kind == "broken_frontage":
            # Both mouths lead into this gap, but only one partial bank survives.
            if p == b:
                cv2.line(lines, (a - 24, p), (x + dx // 2, p), 1, pen)
        elif kind == "dashed":
            for u in range(a - 20, c, 56):
                cv2.line(lines, (u, p), (u + 20, p), 1, pen)
        elif kind != "blank" and not (kind == "spur" and p == b):
            cv2.line(lines, (a - 24, p), (c + 24, p), 1, pen)
    if kind in {"sealed", "cul_de_sac"}:
        cv2.line(lines, (a, b - 20), (a, d + 20), 1, pen)
        cv2.line(lines, (c, b - 20), (c, d + 20), 1, pen)
    if kind == "island":
        cv2.rectangle(lines, (x - 31, y - 23), (x + 31, y + 23), 1, pen)
    if kind == "lettering":
        cv2.putText(lines, "80 ST", (x - 54, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 1, 1, 3)

    def turn(layer):
        return cv2.warpAffine(layer, rotation, layer.shape[::-1], flags=cv2.INTER_NEAREST)

    first = turn(old)
    return first, turn(addition) & (1 - first), turn(lines)


def exercise(count=40):
    stats = {}
    for kind in POSITIVE + NEGATIVE:
        out = Counter()
        for seed in range(count):
            try:
                _check_paper(*scene(kind, seed), 10, [])
            except ValueError as why:
                out[str(why)] += 1
            else:
                out["accepted"] += 1
        stats[kind] = dict(out)
    return stats


def dilution():
    """The same sizeable gap remains inside progressively busier uncertainty boxes."""
    draft = np.ones((384, 384), np.uint8)
    draft[156:228, 130:254] = 0
    counters = {}
    for side in range(128, 385, 8):
        offset = (384 - side) // 2
        box = [offset * STEP] * 2 + [(offset + side) * STEP] * 2
        reserve = []
        base = list(
            _unexplained(draft, np.zeros_like(draft), [SimpleNamespace(box=box)], reserve=reserve)
        )
        counters[side] = (len(base), len(base) + len(reserve))
    return counters


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print(json.dumps(dict(proposals=exercise(), screen=dilution()), indent=2))
