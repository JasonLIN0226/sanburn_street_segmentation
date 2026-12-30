"""Opt-in experiment for runner.py Initial. Change only model-facing receipt text.

The full, native tool receipt and display hash remain in the runner's audit log.
No geometry or pixel data is generated here. Unknown formats pass through intact.
"""

from __future__ import annotations

import json
import re


def _size(value):
    return (
        isinstance(value, list) and len(value) == 2 and all(type(v) is int and v > 0 for v in value)
    )


def _reduce(parts):
    if not isinstance(parts, list) or len(parts) not in (3, 5, 7, 9):
        return parts
    if parts[0].get("type") != "input_text":
        return parts
    manifest = json.loads(parts[0]["text"])
    tiles = manifest["tiles"]
    if not isinstance(tiles, list) or len(tiles) * 2 + 1 != len(parts):
        return parts
    compact = [parts[0]]
    for i, tile in enumerate(tiles):
        desc, image = parts[1 + i * 2 : 3 + i * 2]
        if desc.get("type") != "input_text" or set(desc) != {"type", "text"}:
            return parts
        if image.get("type") != "input_image" or image.get("detail") != "high":
            return parts
        meta = json.loads(desc["text"])
        if set(meta) != {"file_sha256", "path", "native_size", "display_size"}:
            return parts
        if not tile["id"] or not meta["path"] or tile["path"] != meta["path"]:
            return parts
        if not re.fullmatch(r"[0-9a-f]{64}", meta["file_sha256"]):
            return parts
        native, display = meta["native_size"], meta["display_size"]
        x, y, right, bottom = tile["box"]
        if not _size(native) or not _size(display) or native != [right - x, bottom - y]:
            return parts
        # The header above still gives the exact path, id, native box and side flags.
        sizes = {"native_size": native, "display_size": display}
        compact.extend([{"type": "input_text", "text": json.dumps(sizes)}, image])
    return compact


def compact_receipts(parts):
    """Preserve the exact manifest and original image objects. Fail open on schema drift."""
    try:
        return _reduce(parts)
    except (KeyError, AttributeError, ValueError, TypeError, IndexError):
        return parts


def install(runner):
    """Install in a fresh single-case runner only. Returns the previous dispatch function."""
    previous = runner.execute_tool_call

    def tool(call, sequence):
        receipt = previous(call, sequence)
        if call["name"] in {"record_source_batch", "view_source_details"}:
            return {**receipt, "output": compact_receipts(receipt["output"])}
        return receipt

    runner.execute_tool_call = tool
    return previous
