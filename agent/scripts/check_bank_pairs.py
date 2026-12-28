"""Reproducible stroke stress test using synthetic images only.

Run python -m scripts.check_bank_pairs from agent/. Tests local ink detection
at known transverse spans. A paired stroke alone cannot establish street access.
"""

import json
import math
import random

import numpy as np
from PIL import Image, ImageDraw

from streetops.bank_pairs import measure_pair
from streetops.geometry_memory import Section


def sample(rng, case):
    ang = rng.random() * math.pi
    n = np.array([math.cos(ang), math.sin(ang)])
    v = np.array([-n[1], n[0]])
    width = rng.randint(90, 320)
    d = width / 2
    pen = rng.choice([2, 3, 5, 7, 9])
    base = np.array([360, 360])

    def pt(x, y=0):
        return tuple(np.rint(base + x * n + y * v).astype(int).tolist())

    def stroke(x, a, b):
        draw.line([pt(x, a), pt(x, b)], fill="#201b15", width=pen)

    im = Image.new("RGB", (720, 720), (235, 223, 213))
    draw = ImageDraw.Draw(im)
    if case == "tint":
        draw.polygon([pt(-d, -206), pt(d, -206), pt(d, 206), pt(-d, 206)], fill="#e87b77")
    if case == "dashed":
        for i in range(-191, 183, 28):
            stroke(-d, i, i + 16)
    elif case == "gap":
        stroke(-d, -185, -16)
        stroke(-d, 16, 185)
    elif case != "single":
        stroke(-d, -185, 185)
    if case == "rail":
        stroke(-26, -168, 168)
        stroke(26, -168, 168)
    if case == "rival":
        stroke(-d + 15, -160, 160)
    if case == "clutter":
        for _ in range(45):
            x, y = pt(rng.uniform(-d, d), rng.randint(-128, 128))
            draw.text((x, y), rng.choice(["B", "E", "F", "2", "7"]), fill="black")
    stroke(d, -185, 185)
    a, b = (
        pt(-d + rng.randint(-4, 4), rng.randint(-2, 2)),
        pt(d + rng.randint(-4, 4), rng.randint(-2, 2)),
    )
    s = Section(road_id="road", a=list(a), b=list(b))
    out = measure_pair(im, s)
    if out is None:
        return False, 0
    assert out == measure_pair(im, Section(road_id="inverse", a=list(b), b=list(a)))
    # Measure normal distance to each known stroke, independent of the sampled length.
    err = max(abs(abs((np.array(p) - base) @ n) - d) for edge in out for p in edge)
    return True, float(err)


def assess():
    rng = random.Random(831342)
    result = {}
    for kind in ("solid", "clutter", "single", "dashed", "gap", "tint", "rail", "rival"):
        trials = [sample(rng, kind) for _ in range(80)]
        errors = [err for detected, err in trials if detected]
        result[kind] = dict(
            accepted=len(errors), total=len(trials), max_endpoint_error_px=max(errors, default=None)
        )
    return result


if __name__ == "__main__":
    print(json.dumps(assess(), indent=2))
