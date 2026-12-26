"""Apply the local context pass to an untouched large-sheet initial draft.

Consumes a native source, inventory and mask. No inference, model transcripts,
historic predictions, or review labels. Writes a separate, unsigned candidate.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.a03.context import finish_context
from streetops.config import MAX_INVENTORY, workflow_version
from streetops.contracts import load_inventory
from streetops.masks import digest, json_bytes, labelme, load_mask, validate_size
from streetops.render import render
from streetops.surface import inner_surface


def _draw(image, inventory):
    center, alerts, roads = render(image, inventory, trace_banks=True)
    mask, trace = inner_surface(image, center, inventory)
    return mask, dict(alerts=alerts, roads=roads, surface=trace)


def finish(draft: Path, output: Path):
    if output.exists():
        raise FileExistsError("Choose a new output folder")
    source = draft / "source.png"
    plan = draft / "inventory.json"
    mask_path = draft / "mask.png"
    if plan.stat().st_size > MAX_INVENTORY:
        raise ValueError("Oversized inventory")
    with Image.open(source, formats=("PNG",)) as scan:
        validate_size(*scan.size)
        if scan.n_frames != 1:
            raise ValueError("Use a single native scan")
        image = scan.convert("RGB")
    inventory = load_inventory(json.loads(plan.read_bytes()), image.size)
    # Verify that the inventory and source reproduce this exact pre-edit
    # mask. This is a geometry check. It never invokes the model gateway.
    parent, _ = _draw(image, inventory)
    if not np.array_equal(parent > 0, load_mask(mask_path)):
        raise ValueError("Source and inventory do not reproduce this initial surface mask")
    del parent
    started = time.monotonic()
    revised, counts = finish_context(image, inventory)
    checked = time.monotonic()
    if load_inventory(revised, image.size) != revised:
        raise ValueError("Invalid updated inventory")
    mask, checks = _draw(image, revised)
    drawn = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, output / "source.png")
    Image.fromarray(mask).save(output / "mask.png")
    (output / "inventory.json").write_bytes(json_bytes(revised))
    (output / "labelme.json").write_bytes(json_bytes(labelme(mask)))
    (output / "checks.json").write_bytes(json_bytes(checks))
    for name in ("mask.png", "labelme.json"):
        if not np.array_equal(load_mask(output / name), mask > 0):
            raise ValueError("Output mask verification failed")
    record = dict(
        method="Local geometry pass on an existing initial draft. Awaiting review.",
        workflow=workflow_version(),
        new_model_calls=0,
        parent={p.name: digest(p) for p in (source, plan, mask_path)},
        checksum={p.name: digest(p) for p in sorted(output.iterdir())},
        counts=counts,
        geometry_s=round(checked - started, 6),
        render_s=round(drawn - checked, 6),
        total_s=round(time.monotonic() - started, 6),
    )
    if record["checksum"]["source.png"] != record["parent"]["source.png"]:
        raise ValueError("Source changed during export")
    (output / "candidate.json").write_bytes(json_bytes(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "draft", type=Path, help="Folder with source.png, inventory.json and mask.png"
    )
    parser.add_argument("output", type=Path, help="New folder for the unsigned candidate")
    args = parser.parse_args()
    result = finish(args.draft, args.output)
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
