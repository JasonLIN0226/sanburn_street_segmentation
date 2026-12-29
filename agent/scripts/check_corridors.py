"""Offline A41/A42 geometry control. Six matching pairs with and without overprint.

Keep every offered region so changes in the model's decisions cannot influence
the comparison. The target is defined by the synthetic layout alone.
"""

import json
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.check_review_support import NEGATIVE, POSITIVE
from scripts.check_review_support import scene as review_scene
from streetops.contracts import Observation, check_plan, tiles
from streetops.corridors import corridors
from streetops.perception import _distance, survey
from streetops.render import render
from streetops.review_support import _check_paper

SETTINGS = [(0, 38), (18, 42), (36, 48), (55, 38), (78, 42), (89, 48)]


def scene(angle, width, overprint):
    """Three narrow passages, a grid of broad streets and dashed centerlines."""
    background, ink = (216, 209, 198), (37, 29, 25)
    image = Image.new("RGB", (2400, 2400), background)
    draw = ImageDraw.Draw(image)
    layers = [Image.new("L", image.size) for _ in range(4)]
    target, channels, buildings, roi = map(ImageDraw.Draw, layers)
    for col in range(1, 6):
        for row in range(1, 6):
            x, y = 345 * col, 345 * row
            parcels = [(x, y, x + 255, y + 255)]
            if (col, row) in {(2, 2), (2, 4), (4, 3)}:
                left = x + 127 - width // 2
                right = left + width
                parcels = [(x, y, left, y + 255), (right, y, x + 255, y + 255)]
                target.rectangle((left, y, right, y + 255), fill=255)
                channels.rectangle((left + 4, y + 4, right - 4, y + 251), fill=255)
                if overprint:
                    mid = left + width // 2
                    for z in range(y + 96, y + 96 + 4 * 19, 19):
                        draw.line((left + 3, z, right - 3, z), fill=ink, width=4)
                        draw.line((mid, z - 5, mid, z + 5), fill=ink, width=4)
            for a, b, c, d in parcels:
                draw.rectangle((a, b, c, d), fill=(221, 148, 158), outline=ink, width=6)
                buildings.rectangle((a + 16, b + 16, c - 16, d - 16), fill=255)
                for z in range(b + 50, b + 250, 50):
                    draw.line((a, z, c, z), fill=ink, width=2)
    for x in (600, 945, 1290, 1635):
        target.rectangle((x, 345, x + 90, 1980), fill=255)
        target.rectangle((345, x, 1980, x + 90), fill=255)
        for y in range(340, 1981, 46):
            draw.line((x + 45, y, x + 45, y + 21), fill=ink, width=2)
            draw.line((y, x + 45, y + 21, x + 45), fill=ink, width=2)
    roi.rectangle((395, 395, 1930, 1930), fill=255)
    rotated = image.rotate(angle, Image.Resampling.BICUBIC, fillcolor=background)
    return rotated, [np.asarray(layer.rotate(angle)) != 0 for layer in layers]


def exercise(angle, width, overprint):
    image, (target, channels, buildings, roi) = scene(angle, width, overprint)
    notes = [
        Observation(tile_id=t["id"], roads=[], observation="grid", edge="grid", nonroad="grid")
        for t in tiles(*image.size)
    ]
    versions = []
    for extract in (survey, corridors):
        sheet = extract(image)
        ids = [region["id"] for region in sheet.regions()]
        plan = sheet.plan(sheet.mask(ids))
        inventory = check_plan(plan, notes, image.size)
        mask = render(image, inventory, trace_banks=True)[0] > 0
        missing = _distance(~mask) > 15
        excess = _distance(~target) > 15
        versions.append(
            dict(
                channel=round(100 * float(missing[channels].mean()), 2),
                miss=round(100 * float(missing[target & roi].mean()), 3),
                extra=round(100 * float(excess[mask & roi].mean()), 3),
                build=int((mask & buildings).sum()),
                n=len(ids),
            )
        )
    return dict(angle=angle, width=width, overprint=overprint, versions=versions)


def check_openings(count=40):
    """Compare the same native support check with and without paired banks.

    The spur has the same first approach but no second one. Use its existing
    mask to keep the new surface, rotation and ink fixed while removing an exit.
    """
    single = {"paired_open": "street_gap", "paired_letters": "lettering", "single_dashed": "dashed"}
    for kind in (*POSITIVE, *NEGATIVE, *single):
        accepted = [0, 0]
        for seed in range(count):
            old, added, ink = review_scene(single.get(kind, kind), seed)
            if kind in single:
                old = review_scene("spur", seed)[0]
            for mode in (False, True):
                try:
                    _check_paper(old, added, ink, 10, [], corridor=mode)
                except ValueError:
                    continue
                accepted[int(mode)] += 1
        yield kind, accepted


def main():
    cv2.setNumThreads(1)
    rows = [exercise(a, w, labels) for a, w in SETTINGS for labels in (True, False)]
    for r in rows:
        print(json.dumps(r, allow_nan=False))
    for i, name in enumerate(("A41", "A42")):
        loss = mean(r["versions"][i]["channel"] for r in rows if r["overprint"])
        print(f"{name} mean missed passage area with overprint {loss:.2f}%")
    for kind, (prior, current) in check_openings():
        print(f"{kind} accepted out of 40, old={prior}, new={current}")
        if kind in NEGATIVE + ("single_dashed",) and current:
            raise SystemExit(f"Unsafe opening accepted in {kind}")
        if kind in POSITIVE + ("paired_open", "paired_letters") and current < max(38, prior):
            raise SystemExit(f"Lost street opening in {kind}")
    for r in rows:
        current = r["versions"][1]
        if (
            current["build"]
            or current["channel"] >= 1
            or current["miss"] >= 0.3
            or current["extra"] >= 0.2
        ):
            raise SystemExit(f"Geometry control failed {r}")


if __name__ == "__main__":
    main()
