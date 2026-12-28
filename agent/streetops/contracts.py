"""Tool contracts and policy checks shared by the network, replay and worker paths."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StringConstraints, model_validator

from .masks import validate_size

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2400)]
Id = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]
Point = Annotated[list[int], Field(min_length=2, max_length=2)]
Box = Annotated[list[int], Field(min_length=4, max_length=4)]
Ring = Annotated[list[Point], Field(min_length=3, max_length=384)]
Radius = Annotated[int, Field(ge=0, le=48)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Observation(Model):
    tile_id: Id
    roads: list[Id] = Field(max_length=100)
    observation: Text
    nonroad: Text
    edge: Text


class RetryTiles(ValueError):
    """One correction may replace only the identified invalid window records."""


class Batch(Model):
    observations: list[Observation] = Field(min_length=1, max_length=4)


class Exit(Model):
    id: Id
    evidence: Text
    side: Literal["north", "south", "east", "west", "panel"] | None
    endpoints: Annotated[list[Point], Field(min_length=2, max_length=2)] | None


Basis = Literal["junction", "width", "frame"]


class InferredEdge(Model):
    index: int = Field(ge=0, le=383)
    via: Basis


class Road(Model):
    id: Id
    name: Text
    polygon: Ring
    evidence: Text
    continuation: Text
    obstacles: list[Text] = Field(max_length=100)
    exits: list[Exit] = Field(max_length=48)
    radius: Radius
    fixed_edges: list[int] = Field(max_length=384)
    # Keep this off the legacy model tool schema. Key by directed coordinates
    # so splicing printed points or rotating a ring cannot relabel its edges.
    _inferred: dict[tuple, Basis] = PrivateAttr(default_factory=dict)

    def edge(self, i):
        return tuple(self.polygon[i]), tuple(self.polygon[(i + 1) % len(self.polygon)])

    def attach_inferences(self, edges):
        if not isinstance(edges, list) or len(edges) > len(self.fixed_edges):
            raise ValueError("Invalid inferred edges")
        if not edges:
            return
        fixed = set(self.fixed_edges)
        counts = Counter(self.edge(i) for i in fixed if 0 <= i < len(self.polygon))
        for item in edges:
            tag = InferredEdge.model_validate(item)
            i = tag.index
            if (
                i not in fixed
                or i >= len(self.polygon)
                or counts[self.edge(i)] != 1
                or self.edge(i) in self._inferred
            ):
                raise ValueError("An inferred edge needs a distinct fixed start")
            self._inferred[self.edge(i)] = tag.via

    def inferences(self):
        if not self._inferred:
            return {}
        return {
            i: self._inferred[self.edge(i)]
            for i in sorted(self.fixed_edges)
            if self.edge(i) in self._inferred
        }


class Exclusion(Model):
    polygon: Ring
    radius: Radius
    evidence: Text


class Issue(Model):
    id: Id
    evidence: Text
    box: Box | None


class Alias(Model):
    draft_id: Id
    road_id: Id


class Plan(Model):
    roads: list[Road] = Field(max_length=120)
    exclusions: list[Exclusion] = Field(max_length=128)
    unresolved: list[Issue] = Field(max_length=200)
    aliases: list[Alias] = Field(max_length=240)
    dismissed: list[Issue] = Field(max_length=100)


class Sheet(Model):
    observations: list[Observation] = Field(min_length=1, max_length=12)
    plan: Plan


class Region(Model):
    box: Box
    question: Text


class Details(Model):
    regions: list[Region] = Field(min_length=1, max_length=4)


class NativeViews(Details):
    # Internal tool output only. The model can request at most four regions.
    regions: list[Region] = Field(min_length=1, max_length=8)


class TileReview(Model):
    tile_id: Id
    observation: Text
    issues: list[Issue] = Field(max_length=20)


class ReviewBatch(Model):
    reviews: list[TileReview] = Field(min_length=1, max_length=2)


class ExitReview(Model):
    road_id: Id
    exit_id: Id
    status: Literal["labelled", "uncertain", "not_road", "short"]
    evidence: Text


class Corners(Model):
    northwest: Text
    northeast: Text
    southwest: Text
    southeast: Text


class Verdict(Model):
    observation: Text
    corners: Corners
    exits: list[ExitReview] = Field(max_length=240)
    issues: list[Issue] = Field(max_length=100)
    action: Literal["retain", "revise", "escalate"]


class Stroke(Model):
    mode: Literal["paint", "erase"]
    radius: Annotated[int, Field(ge=1, le=160)]
    points: list[Point] = Field(min_length=1, max_length=4096)


class Correction(Model):
    revision: int
    mask_sha256: Id
    strokes: list[Stroke] = Field(default_factory=list, max_length=128)
    reason: Text
    use_ink_center: bool = False

    @model_validator(mode="after")
    def one_operation(self):
        if self.use_ink_center == bool(self.strokes):
            raise ValueError("Choose either a boundary switch or brush strokes")
        return self


class Decision(Model):
    revision: int
    mask_sha256: Id
    action: Literal["approve", "reject"]
    note: Text
    acknowledged: list[Id] = Field(max_length=2200)
    active_seconds: int | None = Field(default=None, ge=1, le=86400)


def tiles(width, height, side=2304, overlap=192):
    """Use the same native windows and perimeter-first order as the upstream agent."""
    validate_size(width, height)
    if not 0 <= overlap < side:
        raise ValueError("Invalid tile overlap")

    def offsets(size):
        stop = max(0, size - side)
        return sorted(set(range(0, stop + 1, side - overlap)) | {stop})

    out = []
    for y in offsets(height):
        for x in offsets(width):
            x1, y1 = min(width, x + side), min(height, y + side)
            sides = [
                k
                for k, v in (
                    ("west", x == 0),
                    ("north", y == 0),
                    ("east", x1 == width),
                    ("south", y1 == height),
                )
                if v
            ]
            out.append({"id": f"x{x}_y{y}", "box": [x, y, x1, y1], "sides": sides})
    return sorted(out, key=lambda t: (not t["sides"], t["id"]))


def trim_windows(windows, overlap=192):
    """Trim excess at the final seams, keeping native coordinates and stable coverage IDs."""
    if overlap < 0:
        raise ValueError("Invalid overlap")
    result = [{**tile, "box": list(tile["box"])} for tile in windows]
    for axis in (0, 1):
        spans = sorted({(t["box"][axis], t["box"][axis + 2]) for t in windows})
        cropped = {span: list(span) for span in spans}
        for a, b in zip(spans, spans[1:], strict=False):
            if a[1] - b[0] > overlap:
                start = (a[1] + b[0] - overlap) // 2
                cropped[a][1], cropped[b][0] = start + overlap, start
        for tile in result:
            box = tile["box"]
            box[axis], box[axis + 2] = cropped[tuple(box[axis::2])]
    return result


def exact_ids(actual, expected):
    actual = list(actual)
    expected = list(expected)
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Expected exactly one record for each required ID")


PAIR = re.compile(
    r"\[\s*([0-9]{1,6})\s*,\s*([0-9]{1,6})\s*\]|\(\s*([0-9]{1,6})\s*,\s*([0-9]{1,6})\s*\)"
)


def native_pairs(text, box):
    """Count distinct explicit [x,y] and (x,y) pairs in a half-open native window."""
    left, top, right, bottom = box
    pairs = set()
    for a, b, c, d in PAIR.findall(text):
        x, y = int(a or c), int(b or d)
        if left <= x < right and top <= y < bottom:
            pairs.add((x, y))
    return pairs


def check_batch(batch, windows):
    boxes = {t["id"]: t["box"] for t in windows}
    exact_ids((n.tile_id for n in batch.observations), boxes)
    missing = [
        note.tile_id
        for note in batch.observations
        if note.roads and not native_pairs(note.observation, boxes[note.tile_id])
    ]
    if missing:
        raise ValueError(
            "Record a native [x,y] in observation inside each road tile: " + ", ".join(missing)
        )


def detail_size(box, size):
    """Bound native work and wire dimensions while preserving a slightly oversized field of view."""
    validate_box(box, size)
    x, y, u, v = box
    w, h = u - x, v - y
    if max(w, h) > 3072 or w * h > 2304**2:
        raise ValueError("Choose a focused source box of at most 2304 px on each side.")
    if max(w, h) <= 2304:
        return w, h
    ratio = 2304 / max(w, h)
    return max(1, round(w * ratio)), max(1, round(h * ratio))


def validate_box(box, size, *, crop=False):
    x, y, x1, y1 = box
    if not (0 <= x < x1 <= size[0] and 0 <= y < y1 <= size[1]):
        raise ValueError("Region outside native coordinates")
    if crop and max(x1 - x, y1 - y) > 2304:
        raise ValueError("A detail crop cannot exceed 2304 pixels on either side")


def prior_detail(box, sent):
    """A single earlier native view must contain the entire requested rectangle."""
    x, y, u, v = box
    fits = [(a, b, c, d) for a, b, c, d in sent if a <= x and b <= y and u <= c and v <= d]
    if fits:
        return list(min(fits, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), b)))
    return None


def native_details(request, size):
    """Preserve the complete area of at most four requested rectangles."""
    if not 1 <= len(request.regions) <= 4:
        raise ValueError("Expected one to four source regions")
    parts = []
    for region in request.regions:
        box = region.box
        # Apply the existing native area and long-axis bounds. We only use
        # detail_size for validation, never its suggested downsampled shape.
        detail_size(box, size)
        width, height = box[2] - box[0], box[3] - box[1]
        if max(width, height) <= 2304:
            parts.append(region)
            continue
        axis = 0 if width > height else 1
        first, second = box.copy(), box.copy()
        # Cutting on a multiple of the patch size avoids two partial patches.
        first[axis + 2] = second[axis] = box[axis] + 32 * (max(width, height) // 64)
        parts.extend(region.model_copy(update={"box": b}) for b in (first, second))
    return NativeViews(regions=parts)


def check_plan(plan: Plan, notes: list[Observation], size: tuple[int, int]) -> dict:
    """Reject unsafe geometry and incomplete coverage before any allocation for snapping."""
    width, height = size
    exact_ids((n.tile_id for n in notes), (t["id"] for t in tiles(width, height)))
    ids = {r.id for r in plan.roads}
    if len(ids) != len(plan.roads):
        raise ValueError("Road identifiers must be unique")
    aliases = {a.draft_id: a.road_id for a in plan.aliases}
    if len(aliases) != len(plan.aliases) or not set(aliases.values()) <= ids:
        raise ValueError("Aliases must map unique draft identifiers to final roads")
    used = {s for n in notes for s in n.roads}
    if not set(aliases) <= used:
        raise ValueError("Alias names must appear in observations")
    dismissed = {i.id for i in plan.dismissed}
    if len(dismissed) != len(plan.dismissed) or dismissed & (ids | set(aliases)):
        raise ValueError("Only distinct, unassigned draft IDs may be dismissed")
    # An additional non-road observation is legal even if no tile proposed it as
    # a road. It becomes a human review item; it cannot hide an unmapped tile ID.
    if len(plan.unresolved) + len(plan.dismissed) > 200:
        raise ValueError("Too many combined review items")
    missing = {aliases.get(s, s) for s in used} - ids - dismissed
    if missing:
        raise ValueError(
            "Map every observed road ID to a final road or alias: "
            + ", ".join(sorted(missing))[:300]
        )
    fixed_count = 0
    for road in plan.roads:
        exact_ids((e.id for e in road.exits), {e.id for e in road.exits})
        for exit in road.exits:
            if exit.endpoints:
                a, b = exit.endpoints
                if a == b or any(
                    not (0 <= x <= width and 0 <= y <= height) for x, y in exit.endpoints
                ):
                    raise ValueError("Invalid native street exit endpoints")
        if len(set(road.fixed_edges)) != len(road.fixed_edges) or any(
            i < 0 or i >= len(road.polygon) for i in road.fixed_edges
        ):
            raise ValueError(
                f"Invalid fixed_edges for {road.id}. Use distinct indices from 0 to "
                f"{len(road.polygon) - 1} for this polygon. Recheck the intended segments."
            )
        fixed_count += len(road.fixed_edges)
    if fixed_count > 1400 or sum(len(r.exits) for r in plan.roads) > 240:
        raise ValueError("Excessive junction or exit workload")
    vertices, work = 0, 0
    for obj in [*plan.roads, *plan.exclusions]:
        ring = obj.polygon
        vertices += len(ring)
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in ring):
            raise ValueError("Vertex outside native coordinates")
        if len({tuple(p) for p in ring}) < 3:
            raise ValueError("Fewer than three distinct vertices")
        cross = 0
        fixed = set(getattr(obj, "fixed_edges", ()))
        for i, (x, y) in enumerate(ring):
            u, v = ring[(i + 1) % len(ring)]
            if (x, y) == (u, v):
                raise ValueError("Duplicate consecutive polygon vertex or repeated closing point")
            cross += x * v - u * y
            if i not in fixed:
                work += (int(math.hypot(x - u, y - v)) + 1) * (2 * obj.radius + 1)
        if cross == 0:
            raise ValueError("Degenerate street polygon")
    if vertices > 6000 or work > 32_000_000:
        raise ValueError("Geometry work budget exceeded")
    for issue in plan.unresolved + plan.dismissed:
        if issue.box:
            validate_box(issue.box, size)
    inventory = plan.model_dump(exclude={"aliases", "dismissed"})
    for road, item in zip(plan.roads, inventory["roads"], strict=True):
        if spans := road.inferences():
            item["inferred_edges"] = [dict(index=i, via=via) for i, via in spans.items()]
    inventory["unresolved"].extend(i.model_dump() for i in plan.dismissed)
    inventory["tiles"] = {
        n.tile_id: dict(
            n.model_dump(exclude={"tile_id", "roads"}),
            roads=list(dict.fromkeys(aliases.get(s, s) for s in n.roads if s not in dismissed)),
        )
        for n in notes
    }
    return inventory


def inventory_plan(data):
    """Parse an inventory. Validate against its scan with check_plan before processing."""
    if set(data) != {"tiles", "roads", "exclusions", "unresolved"}:
        raise ValueError("Expected a native street inventory with coverage notes")
    values = data["tiles"]
    notes = [Observation.model_validate(dict(v, tile_id=k)) for k, v in values.items()]
    # The initial archive used both {id,evidence} and {road_id,type,evidence}.
    # Preserve the issue text and the optional mapped-edge coordinates.
    issues = []
    for index, x in enumerate(data["unresolved"], 1):
        issue = dict(x, box=x.get("box"))
        if "id" not in issue and "road_id" in issue and "type" in issue:
            issue["id"] = f"{issue.pop('road_id')}-{issue.pop('type')}-{index}"
        issues.append(issue)
    roads = []
    for r in data["roads"]:
        row = dict(r, exits=[{"side": None, "endpoints": None, **exit} for exit in r["exits"]])
        inferred = row.pop("inferred_edges", [])
        road = Road.model_validate(row)
        road.attach_inferences(inferred)
        roads.append(road)
    plan = Plan.model_validate(
        dict(
            roads=roads,
            exclusions=data["exclusions"],
            unresolved=issues,
            aliases=[],
            dismissed=[],
        )
    )
    return plan, notes


def load_inventory(data, size):
    plan, notes = inventory_plan(data)
    return check_plan(plan, notes, size)


def function_tool(name, cls, description):
    """Leave unsupported string bounds to the second, local Pydantic validation pass."""
    schema = cls.model_json_schema()

    def strict(obj):
        if isinstance(obj, list):
            return [strict(v) for v in obj]
        if not isinstance(obj, dict):
            return obj
        return {
            k: strict(v)
            for k, v in obj.items()
            if k not in {"title", "default", "minLength", "maxLength"}
        }

    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": strict(schema),
    }
