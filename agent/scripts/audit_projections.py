"""Replay the grouped blank-margin check on an existing inventory, with no inference.

Only counts and candidate review boxes are emitted. The source, original
inventory and any human annotations remain untouched.
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from scripts.a03.agent import refine_draft
from scripts.a03.exits import review_extensions
from scripts.a03.margins import propose_margins
from streetops.artifacts import inspect_input
from streetops.contracts import Observation, Plan, check_plan, load_inventory
from streetops.sketch import Sketch


def inspect_projection(source, inventory, *, propose=False, current=False):
    inspect_input(source)
    with Image.open(source) as src:
        image = src.convert("RGB")
    inv = load_inventory(json.loads(inventory.read_bytes()), image.size)
    notes = [
        Observation.model_validate(dict(note, tile_id=key)) for key, note in inv["tiles"].items()
    ]
    tags = [road.pop("inferred_edges", []) for road in inv["roads"]]
    plan = Plan.model_validate(
        {
            **{k: inv[k] for k in ("roads", "unresolved", "exclusions")},
            "aliases": [],
            "dismissed": [],
        }
    )
    marked = plan.model_dump()
    for road, orig, items in zip(marked["roads"], plan.roads, tags, strict=True):
        orig.attach_inferences(items)
        hints = orig.inferences()
        fixed = set(road.pop("fixed_edges"))
        road["polygon"] = [
            {"infer_from": pt, "via": hints[i]}
            if i in hints
            else {"fixed_from": pt}
            if i in fixed
            else pt
            for i, pt in enumerate(road["polygon"])
        ]
    decoded = Sketch.model_validate(marked).to_plan()
    for road in plan.roads:
        road.fixed_edges.sort()
    if plan != decoded:
        raise ValueError("Fixed markers changed the source plan")
    if current:
        revised, aligned, count, extensions = refine_draft(image, decoded, notes)
    else:
        revised, count = review_extensions(image, decoded)
        extensions = 0
        if propose:
            revised, extensions = propose_margins(image, revised, pending=len(plan.unresolved))
    check_plan(revised, notes, image.size)
    report = {
        "roads": len(plan.roads),
        "vertices": sum(len(r.polygon) for r in plan.roads),
        "exits": sum(len(r.exits) for r in plan.roads),
        "located_exits": sum(bool(e.endpoints) for r in plan.roads for e in r.exits),
        "held": count,
        "markers_round_trip": plan == decoded,
        "plan_unchanged": plan == revised,
        "issues_added": len(revised.unresolved) - len(plan.unresolved),
        "review_boxes": [issue.box for issue in revised.unresolved[len(plan.unresolved) :]],
    }
    if current:
        report["bank_alignments"] = aligned
    if propose or current:
        report["provisional"] = 0 if current else extensions
        if current:
            report["margin_reviews"] = extensions
        report["proposal_boxes"] = [
            updated.box
            for initial, updated in zip(
                plan.unresolved, revised.unresolved[: len(plan.unresolved)], strict=True
            )
            if updated != initial
        ]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument(
        "--propose",
        action="store_true",
        help="Also check unresolved openings for provisional exits",
    )
    parser.add_argument(
        "--current",
        action="store_true",
        help="Apply the full grouped source checks with bank alignment and review-only margin checks",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            inspect_projection(
                args.source, args.inventory, propose=args.propose, current=args.current
            ),
            indent=2,
        )
    )
