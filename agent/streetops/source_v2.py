"""V2.0 initial mask. The model reads the scan, asks for detail and draws named roads."""

from __future__ import annotations

import base64
import io
import time

from PIL import Image

from .config import MAX_CALLS
from .contracts import Details, check_plan, exact_ids, validate_box
from .masks import fingerprint
from .provider import text
from .render import render
from .sketch import check_traversal

TOOLS = ("record_source_batch", "view_source_details", "submit_roads")
MAX_ZOOMS = 8


def _view(image, **caption):
    """The original runner shows a PNG preview, with geometry in source coordinates."""
    image.thumbnail((1600, 1600))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return [
        text(dict(caption, display_wh=list(image.size))),
        dict(
            type="input_image",
            detail="high",
            image_url="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        ),
    ]


def _overview(source):
    reduced = source.copy()
    reduced.thumbnail((1600, 1800))
    buf = io.BytesIO()
    reduced.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    with Image.open(buf) as thumb:
        return _view(thumb.convert("RGB"), view="overview", native_wh=list(source.size))


def _observe(agent, groups, remaining):
    parts = _overview(agent.source)
    receipt = {}
    for i, group in enumerate(groups):
        ids = [t["id"] for t in group]
        agent.log("stage", dict(route="source_v2", batch=i + 1, total=len(groups)), "observe")
        parts.append(
            text(
                dict(
                    receipt,
                    phase="read",
                    batch=i + 1,
                    total=len(groups),
                    required_ids=ids,
                    native_wh=list(agent.source.size),
                )
            )
        )
        for tile in group:
            agent.check()
            parts.extend(_view(agent.source.crop(tile["box"]), **tile))
        notes = agent.call(
            f"sheet.{i}",
            "source_v2",
            parts,
            [TOOLS[0]],
            8192,
            lambda batch, required=ids: exact_ids(
                (note.tile_id for note in batch.observations), required
            ),
        )
        agent.notes.extend(notes.observations)
        receipt = dict(batch_receipt=i + 1, saved_observations=notes.model_dump()["observations"])
        agent.log(
            "observed",
            dict(
                ids=ids,
                recorded=len(agent.notes),
                total=len(agent.tiles),
                image_batch_sha256=fingerprint(parts),
            ),
        )
    parts.append(
        text(
            dict(
                receipt,
                phase="plan",
                detail_rounds_remaining=remaining,
                known_road_ids=sorted({r for t in agent.notes for r in t.roads}),
            )
        )
    )
    return parts


def _draw(agent):
    groups = [agent.tiles[i : i + 4] for i in range(0, len(agent.tiles), 4)]
    # Preserve room for an argument correction on every call and a complete final submission.
    limit = min(MAX_ZOOMS, MAX_CALLS // 2 - len(groups) - 1)
    if limit < 0:
        raise ValueError("Sheet exceeds the source workflow call budget")
    parts = _observe(agent, groups, limit)
    agent.log("stage", dict(route="source_v2", candidate=1), "plan")

    def validate(value):
        if isinstance(value, Details):
            seen = agent.requested.copy()
            for region in value.regions:
                validate_box(region.box, agent.source.size)
                if tuple(region.box) in seen:
                    raise ValueError(
                        "This exact detail is already present. Use it or choose another box."
                    )
                seen.add(tuple(region.box))
            return value
        check_traversal(value)
        return check_plan(value, agent.notes, agent.source.size)

    for i in range(limit + 1):
        allowed = ["submit_roads"]
        if i < limit:
            allowed.append("view_source_details")
        result = agent.call(
            f"sheet.{len(groups) + i}", "source_v2", parts, allowed, 32768, validate
        )
        if not isinstance(result, Details):
            return result
        left = limit - i - 1
        agent.log(
            "details", dict(round=i + 1, remaining=left, regions=[r.box for r in result.regions])
        )
        for region in result.regions:
            agent.check()
            agent.requested.add(tuple(region.box))
            parts.extend(
                _view(
                    agent.source.crop(region.box),
                    **region.model_dump(),
                    detail_rounds_remaining=left,
                )
            )
    raise RuntimeError("Missing source geometry")


def run(agent):
    if agent.notes or agent.requested:
        raise ValueError("Start from a fresh sheet")
    inventory = _draw(agent)
    agent.log(
        "inventory",
        dict(
            candidate=1,
            roads=len(inventory["roads"]),
            unresolved=len(inventory["unresolved"]),
            sha256=fingerprint(inventory),
        ),
    )
    agent.log("stage", {"candidate": 1}, "render")
    start = time.monotonic()
    mask, alerts, roads = render(agent.source, inventory, agent.check)
    agent.log(
        "rendered",
        dict(
            candidate=1,
            street_pixels=int(mask.astype(bool).sum()),
            seconds=round(time.monotonic() - start, 4),
        ),
    )
    return inventory, mask, alerts, roads, None
