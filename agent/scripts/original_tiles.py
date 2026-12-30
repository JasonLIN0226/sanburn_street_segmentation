"""Measure a source-only CPU optimization independently of model ablations.

Use in place of the setup loop that calls workflow.make_crop for every
source tile in a *new* Initial case. One decoded image lives for one loop.
No model inputs, conditioning or answer reuse across cases.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_tiles(work, state):
    """Produce the original native PNGs, in order, for an untouched source manifest."""
    work = Path(work)
    target = work / "source_tiles"
    tiles = state["tiles"]
    if (
        state["phase"] != "source"
        or not tiles
        or not target.is_dir()
        or target.is_symlink()
        or any(target.iterdir())
    ):
        raise ValueError("Use a fresh source tile directory")
    w, h = state["size_wh"]
    seen = set()
    for tile in tiles:
        x, y, right, bottom = tile["box"]
        key = tile["id"]
        if (
            tile["source_status"] != "pending"
            or not all(type(i) is int for i in (x, y, right, bottom))
            or not (0 <= x < right <= w and 0 <= y < bottom <= h)
            or key != f"x{x}_y{y}"
            or key in seen
        ):
            raise ValueError("Invalid Initial tile")
        seen.add(key)
    source = Path(state["source"])
    # Hash and decode identical bytes. Never rely on a filename as the cache key.
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != state["source_sha256"]:
        raise ValueError("Source changed")
    receipts = []
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (w, h) or image.mode != "RGB" or image.format != "PNG":
            raise ValueError("Use the native RGB PNG from Initial")
        image.load()
        for tile in tiles:
            path = target / (tile["id"] + ".png")
            with image.crop(tuple(tile["box"])) as crop, path.open("xb") as fd:
                crop.save(fd, format="PNG")
            receipts.append({"crop": str(path), "crop_sha256": _digest(path)})
    if _digest(source) != state["source_sha256"]:
        raise ValueError("Source changed during setup. Discard this incomplete case.")
    return receipts
