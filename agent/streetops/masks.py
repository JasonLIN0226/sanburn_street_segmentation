"""Native-resolution masks. A LabelMe imagePath is metadata, never a file to open."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

MAX_PIXELS = 86_000_000
MAX_SIDE = 16_384


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(data) -> bytes:
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def fingerprint(data) -> str:
    return hashlib.sha256(json_bytes(data)).hexdigest()


def validate_size(w: int, h: int) -> None:
    if (
        type(w) is not int
        or type(h) is not int
        or min(w, h) < 1
        or max(w, h) > MAX_SIDE
        or w * h > MAX_PIXELS
    ):
        raise ValueError("Invalid raster dimensions or pixel budget exceeded")


def binary(array: np.ndarray) -> np.ndarray:
    """Accept only binary masks. Mixed 1/255 is considered ambiguous."""
    if array.ndim != 2 or array.dtype.kind not in "biu":
        raise ValueError("Expected one binary integer mask plane")
    validate_size(array.shape[1], array.shape[0])
    hi = int(array.max())
    if hi not in (0, 1, 255) or not np.all((array == 0) | (array == hi)):
        raise ValueError("Expected 0/1 or 0/255, without probabilities or class IDs")
    return array != 0


def _raster(source, expected=None):
    try:
        with Image.open(source, formats=("PNG", "TIFF")) as im:
            validate_size(*im.size)
            if expected is not None and im.size != expected:
                raise ValueError("Native mask dimensions differ from the declared frame")
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError("Multiple frames in a single mask")
            return binary(np.asarray(im))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("Invalid mask image") from exc


def labelme(mask: np.ndarray) -> dict:
    """Encode one native st1 mask with inclusive corners, preserving holes."""
    plane = Image.fromarray(binary(mask).astype(np.uint8))
    shapes = []
    if bounds := plane.getbbox():
        left, top, right, bottom = bounds
        buf = io.BytesIO()
        plane.crop(bounds).save(buf, format="PNG")
        shapes.append(
            {
                "label": "st1",
                "shape_type": "mask",
                "flags": {},
                "description": "",
                "group_id": None,
                "points": [[left, top], [right - 1, bottom - 1]],
                "mask": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        )
    return {
        "version": "7.11.0",
        "flags": {},
        "imagePath": "source.png",
        "imageData": None,
        "imageHeight": plane.height,
        "imageWidth": plane.width,
        "shapes": shapes,
    }


def decode_labelme(document: dict, *, positive=("st1",), negative=()) -> np.ndarray:
    width, height = document["imageWidth"], document["imageHeight"]
    validate_size(width, height)
    if set(positive) & set(negative):
        raise ValueError("Foreground and exclusion labels overlap")
    shapes = document["shapes"]
    if not isinstance(shapes, list) or len(shapes) > 5000:
        raise ValueError("Invalid shape list")
    planes = [np.zeros((height, width), dtype=bool), None]
    work = 0
    for s in shapes:
        name = s["label"]
        if name not in positive and name not in negative:
            raise ValueError(f"Unmapped LabelMe label: {name!r}")
        index = int(name in negative)
        if planes[index] is None:
            planes[index] = np.zeros_like(planes[0])
        dst = planes[index]
        pts = s["points"]
        if not pts or any(
            len(p) != 2
            or any(type(v) not in (float, int) for v in p)
            or not (0 <= p[0] <= width and 0 <= p[1] <= height)
            for p in pts
        ):
            raise ValueError("LabelMe coordinate outside frame")
        kind = s.get("shape_type", "polygon")
        if kind == "mask":
            if len(pts) != 2 or any(int(v) != v for p in pts for v in p):
                raise ValueError("Mask coordinates must be two integer corners")
            (x, y), (x1, y1) = [[int(v) for v in p] for p in pts]
            if x1 < x or y1 < y or x1 >= width or y1 >= height:
                raise ValueError("Invalid inclusive mask bounds")
            work += (x1 + 1 - x) * (y1 + 1 - y)
            if work > MAX_PIXELS * 5:
                raise ValueError("Embedded mask work limit exceeded")
            pixels = _raster(
                io.BytesIO(base64.b64decode(s["mask"], validate=True)),
                (x1 + 1 - x, y1 + 1 - y),
            )
            dst[y : y1 + 1, x : x1 + 1] |= pixels
        elif (kind == "polygon" and len(pts) >= 3) or (kind == "rectangle" and len(pts) == 2):
            # LabelMe uses Pillow's rasterization, including fractional-vertex truncation.
            coords = [tuple(pt) for pt in pts]
            x0, y0 = map(int, map(min, zip(*coords, strict=True)))
            x1, y1 = map(int, map(max, zip(*coords, strict=True)))
            x1 = min(width - 1, x1)
            y1 = min(height - 1, y1)
            if x0 > x1 or y0 > y1:
                raise ValueError("Empty shape extent")
            work += (x1 + 1 - x0) * (y1 + 1 - y0)
            if work > MAX_PIXELS * 50:
                raise ValueError("Polygon work limit exceeded")
            local = Image.new("L", (x1 + 1 - x0, y1 + 1 - y0))
            draw = ImageDraw.Draw(local)
            if kind == "polygon":
                draw.polygon([(x - x0, y - y0) for x, y in coords], fill=1, outline=1)
            else:
                draw.rectangle((0, 0, x1 - x0, y1 - y0), fill=1)
            dst[y0 : y1 + 1, x0 : x1 + 1] |= np.asarray(local, dtype=bool)
        else:
            raise ValueError("Unsupported or malformed LabelMe shape")
    if planes[1] is not None:
        planes[0] &= ~planes[1]
    return planes[0]


def load_mask(path: Path, **kwargs) -> np.ndarray:
    if path.suffix.lower() == ".json":
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Annotation JSON exceeds 32 MiB")
        return decode_labelme(json.loads(path.read_bytes()), **kwargs)
    return _raster(path)
