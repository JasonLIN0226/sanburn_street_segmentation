"""Offline visibility experiment. Propose boxes from pre-review risks, without labels or edits."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from streetops.geometry_memory import GeometryMemory
from streetops.masks import validate_size
from streetops.ranked_review import _display, _select

POLICIES = ("original", "ranked", "cluster")


def _covered(points, boxes):
    return {
        i
        for i, risk in enumerate(points)
        for x, y in [risk["at"]]
        if any(a <= x < c and b <= y < d for a, b, c, d in boxes)
    }


def _alternatives(ranked, action, size):
    def window(point):
        items = []
        GeometryMemory.nominate(items, size, action, point, "offline")
        return items[0]["box"]

    points = [p for p in ranked if p["action"] == action]
    boxes = [window(p["at"]) for p in _select(points, action)]
    seen = _covered(points, boxes)
    result = {k: boxes for k in POLICIES}
    if len(boxes) != 2 or len(seen) == len(points):
        return result

    # Keep the highest-ranked view. Move the other only for a strict superset
    # of covered risks. Opposite edit directions have separate permissions.
    def choose(centers):
        scored = []
        for center in centers:
            box = window(center)
            proposed = [boxes[0], box]
            hit = _covered(points, proposed)
            if not seen < hit:
                continue
            new = [points[i] for i in sorted(hit - seen)]
            gain = math.fsum(r["score"] for r in new)
            if gain <= 0:
                continue
            a, b, c, d = box
            offset = math.fsum(
                r["score"] * math.dist(r["at"], ((a + c) / 2, (b + d) / 2)) for r in new
            )
            scored.append((-gain, offset, box))
        return [boxes[0], min(scored)[2]] if scored else boxes

    unseen = [p["at"] for i, p in enumerate(points) if i not in seen]
    midpoints = [
        [round((a + b) / 2) for a, b in zip(p, q, strict=True)] for p, q in combinations(unseen, 2)
    ]
    result["ranked"] = choose(unseen)
    result["cluster"] = choose(unseen + midpoints)
    return result


def plans(retrieval, size):
    """Return fixed-size window sets, never a new mask or a predicted gain."""
    validate_size(*size)
    choices = retrieval["shortlist"]
    if retrieval["candidates"] != len(choices) or len(choices) > 12:
        raise ValueError("Need a complete pre-review shortlist")
    for row in choices:
        if (
            row["action"] not in {"add", "remove"}
            or not math.isfinite(row["score"])
            or row["score"] < 0
        ):
            raise ValueError("Bad risk")
        x, y = row["at"]
        if type(x) is not int or type(y) is not int or not 0 <= x < size[0] or not 0 <= y < size[1]:
            raise ValueError("Risk outside sheet")
    groups = {a: _alternatives(choices, a, size) for a in ("add", "remove")}

    def displays(key):
        # Identical boxes share a single clean/overlay pair in the actual tool.
        unique = {tuple(box) for group in groups.values() for box in group[key]}
        return sorted(_display(box) for box in unique)

    if any(displays(key) != displays("original") for key in POLICIES[1:]):
        raise ValueError("Changed number or size of unique image pairs")
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("retrieval", type=Path, help="The data object of one geometry_retrieval event")
    p.add_argument("width", type=int)
    p.add_argument("height", type=int)
    args = p.parse_args()
    print(
        json.dumps(
            plans(json.loads(args.retrieval.read_bytes()), (args.width, args.height)), indent=2
        )
    )
