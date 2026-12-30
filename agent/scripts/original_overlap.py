"""Study only. Cut excess grid overlap on the original displayed pixel lattice.

The Initial agent buys a 1600-pixel view of a 2304-pixel crop. At the far
side of the grid the last origin is moved inward to fill the tile. Clipping
in steps of 36 native pixels equals exactly 25 already-displayed pixels.
Keep the requested overlap, at least 2/3 of each original axis and all exits.
Both endpoints of the native-to-display affine stay exact.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from PIL import Image

EDGE = 2304
SHARED = 192
VIEW = 1600


@dataclass(frozen=True)
class Clip:
    before: tuple[int, int, int, int]
    after: tuple[int, int, int, int]

    @property
    def id(self):
        return f"x{self.after[0]}_y{self.after[1]}"

    def crop(self, image, display=False):
        length = VIEW if display else EDGE
        if image.size != (length, length):
            raise ValueError("Unexpected source or display canvas")
        left, top = ((self.after[i] - self.before[i]) * length for i in (0, 1))
        if left % EDGE or top % EDGE:
            raise ValueError("Non-integer display shift")
        return image.crop((left // EDGE, top // EDGE, length, length))


def _starts(size):
    ends = size - EDGE
    starts = list(range(0, ends + 1, EDGE - SHARED))
    if starts[-1] != ends:
        starts.append(ends)
    return starts


def _shift(starts):
    shifts = dict.fromkeys(starts, 0)
    if len(starts) > 1:
        excess = starts[-2] + EDGE - starts[-1] - SHARED
        shifts[starts[-1]] = min(excess, EDGE // 3) // 36 * 36
    return shifts


def plan(size, tiles):
    """Reject unexpected grids. Reuse the original order, batches and side flags."""
    w, h = size
    if min(w, h) < EDGE:
        return {}
    xs, ys = _starts(w), _starts(h)
    expected = {(x, y, x + EDGE, y + EDGE) for x, y in product(xs, ys)}
    if len(tiles) != len(expected) or {tuple(t["box"]) for t in tiles} != expected:
        raise ValueError("Only the original full Cartesian grid is supported")
    dx, dy = _shift(xs), _shift(ys)
    result = {}
    for t in tiles:
        x, y, right, bottom = t["box"]
        if t["id"] != f"x{x}_y{y}":
            raise ValueError("Tile ID disagrees with coordinates")
        if dx[x] or dy[y]:
            after = (x + dx[x], y + dy[y], right, bottom)
            result[t["id"]] = Clip(tuple(t["box"]), after)
    return result


def install(runner):
    """Attach after setup, before any independent Initial tool is called."""
    case = runner.CASE
    root = case / "run/maps" / runner.MAP_NAME
    workflow, manifest = root / "workflow.json", case / "source_batches.json"
    if (case / "requests.jsonl").exists() or (case / "image_receipts.jsonl").exists():
        raise ValueError("Start with a new case")
    state = json.loads(workflow.read_bytes())
    groups = json.loads(manifest.read_bytes())
    edits = plan(state["size_wh"], state["tiles"])
    prior = runner.image_output
    if not edits:
        return
    mapping = {}
    entries = (t for g in groups for t in g["tiles"])
    for tile, entry in zip(state["tiles"], entries, strict=True):
        name = tile["id"]
        if entry["id"] != name or entry["native_box"] != tile["box"]:
            raise ValueError("State and manifest differ")
        if name not in edits:
            continue
        op = edits[name]
        old = root / "source_tiles" / (name + ".png")
        new = root / "source_tiles" / (op.id + ".png")
        if Path(entry["image"]) != old or new.exists():
            raise ValueError("Unexpected tile path")
        with Image.open(old) as original:
            op.crop(original).save(new, compress_level=1)
        entry.update(id=op.id, native_box=list(op.after), image=str(new))
        tile.update(id=op.id, box=list(op.after))
        mapping[new] = old, op
    runner.save(workflow, state)
    runner.save(manifest, groups)

    def present(paths, record=True, call_id=None):
        targets = [(case / p).resolve() for p in paths]
        if not any(p in mapping for p in targets):
            return prior(paths, record=record, call_id=call_id)
        if not 1 <= len(paths) <= 4:
            raise ValueError("Expected one to four native views")
        records, parts, snapshots = [], [], []
        for target in targets:
            if target not in mapping:
                label, block = prior([target], record=False)
                meta = json.loads(label["text"])
                data = base64.b64decode(block["image_url"].split(",", 1)[1])
            else:
                old, op = mapping[target]
                with Image.open(old) as original:
                    shown = original.convert("RGB")
                    shown.thumbnail((VIEW, VIEW))
                    view = op.crop(shown, display=True)
                buf = io.BytesIO()
                view.save(buf, format="PNG")
                data = buf.getvalue()
                x, y, right, bottom = op.after
                meta = {
                    "path": str(target.relative_to(case)),
                    "file_sha256": runner.digest(target),
                    "native_size": [right - x, bottom - y],
                    "display_size": list(view.size),
                }
                label = {"type": "input_text", "text": json.dumps(meta)}
                block = {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/png;base64," + base64.b64encode(data).decode(),
                }
            parts.extend((label, block))
            records.append(meta)
            if record:
                sha = hashlib.sha256(data).hexdigest()
                path = case / "image_snapshots" / (sha + ".png")
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
                if runner.digest(path) != sha:
                    raise ValueError("Corrupt snapshot")
                snapshots.append(
                    {
                        "source_sha256": meta["file_sha256"],
                        "display_size": meta["display_size"],
                        "snapshot_sha256": sha,
                        "path": str(path.relative_to(case)),
                    }
                )
        if record:
            runner.append(
                case / "image_receipts.jsonl",
                {"stage": runner.stage(), "images": records, "call_id": call_id},
            )
            runner.append(case / "image_snapshots.jsonl", {"images": snapshots})
        return parts

    runner.image_output = present
