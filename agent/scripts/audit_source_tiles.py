"""Check the pixel registration of locally encoded native windows, without inference.

This can also inspect the logical image blocks of a recorded request replay.
It does not infer anything about resizing or attention inside a remote model.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from streetops.artifacts import inspect_input
from streetops.contracts import tiles
from streetops.provider import pixels


def registration(source, window, blocks, *, centers=None):
    """Compare textured JPEG patches to the original scan within a 400 px search."""
    x, y, r, s = window["box"]
    caption, content = blocks
    if caption["type"] != "input_text" or json.loads(caption["text"]) != window:
        raise ValueError("Unexpected source caption")
    if content["type"] != "input_image" or content["detail"] != "high":
        raise ValueError("Unexpected source image")
    prefix = "data:image/jpeg;base64,"
    if not content["image_url"].startswith(prefix):
        raise ValueError("Expected an inline JPEG")
    data = base64.b64decode(content["image_url"][len(prefix) :], validate=True)
    with Image.open(io.BytesIO(data)) as encoded:
        if encoded.size != (r - x, s - y) or encoded.format != "JPEG":
            raise ValueError("Source window dimensions or format changed")
        gray = np.asarray(encoded.convert("L"))
    h, w = gray.shape
    radius = min(64, w // 8, h // 8)
    if radius < 8:
        raise ValueError("Expected a larger source tile")
    reference = np.asarray(source.crop(window["box"]).convert("L"))
    checks = []
    if centers is None:
        centers = [
            (u, v) for u in (w // 6, w // 2, w * 5 // 6) for v in (h // 6, h // 2, h * 5 // 6)
        ]
    for u, v in centers:
        if not (radius <= u <= w - radius and radius <= v <= h - radius):
            raise ValueError("Registration patch outside source tile")
        patch = gray[v - radius : v + radius, u - radius : u + radius]
        if patch.std() < 15:
            continue  # Blank paper cannot register a translation.
        left, top = max(0, u - radius - 400), max(0, v - radius - 400)
        region = reference[top : v + radius + 400, left : u + radius + 400]
        scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (px, py) = cv2.minMaxLoc(scores)
        dx, dy = left + px + radius - u, top + py + radius - v
        checks.append((dx, dy, score))
    return {
        "patches": len(checks),
        "exact_peak": sum(dx == dy == 0 for dx, dy, _ in checks),
        "max_offset_px": max((max(abs(dx), abs(dy)) for dx, dy, _ in checks), default=None),
        "weakest_peak": min((float(score) for _, _, score in checks), default=None),
    }


def summarize(rows):
    return {
        "windows": len(rows),
        "textured_windows": sum(v["patches"] > 0 for v in rows),
        "patches": sum(v["patches"] for v in rows),
        "exact_peak": sum(v["exact_peak"] for v in rows),
        "max_offset_px": max((v["max_offset_px"] for v in rows if v["patches"]), default=None),
        "weakest_peak": min((v["weakest_peak"] for v in rows if v["patches"]), default=None),
    }


def audit(path):
    inspect_input(path)
    with Image.open(path) as src:
        image = src.convert("RGB")
    rows = [registration(image, t, pixels(image.crop(t["box"]), t)) for t in tiles(*image.size)]
    return summarize(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    print(json.dumps(audit(parser.parse_args().scan), indent=2))
