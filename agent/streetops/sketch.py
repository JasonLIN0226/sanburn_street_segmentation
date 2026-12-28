"""Large-sheet tool input. Bind each fixed segment to its actual starting vertex."""

import re
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import Field

from .contracts import (
    Alias,
    Basis,
    Exclusion,
    Exit,
    Id,
    Issue,
    Model,
    Observation,
    Plan,
    Point,
    Radius,
    Region,
    Text,
    validate_box,
)

# Evidence-guided tracing uses the full set of supported link types.
SKETCH_DESCRIPTION = (
    'Trace a printed bank with [x,y], a contextual link with {"infer_from":[x,y],'
    '"via":"junction"} (or "width", "frame"), a cap with {"fixed_from":[x,y]}.'
)


class FixedStart(Model):
    fixed_from: Point


class InferredStart(Model):
    infer_from: Point
    via: Basis


class JunctionStart(InferredStart):
    via: Literal["junction"]


# The stricter solid-only policy and visual repair accept junctions only.
Link = TypeVar("Link", bound=InferredStart)


class SketchRoad(Model, Generic[Link]):
    id: Id
    name: Text
    polygon: list[Point | FixedStart | Link] = Field(min_length=3, max_length=384)
    evidence: Text
    continuation: Text
    obstacles: list[Text] = Field(max_length=100)
    exits: list[Exit] = Field(max_length=48)
    radius: Radius


def _position(vertex):
    if isinstance(vertex, dict):
        return vertex["infer_from"] if "infer_from" in vertex else vertex["fixed_from"]
    return vertex


def _nonzero_starts(ring):
    """Retain the starting marker of each directed edge with nonzero length."""
    points = [_position(v) for v in ring]
    if len({tuple(p) for p in points}) < 3:
        # Leave degenerate rings intact for check_plan to reject. Do not
        # remove a polygon or change the order of independent validation errors.
        return ring
    return [v for i, v in enumerate(ring) if points[i] != points[(i + 1) % len(points)]]


class Sketch(Model, Generic[Link]):
    roads: list[SketchRoad[Link]] = Field(max_length=120)
    exclusions: list[Exclusion] = Field(max_length=128)
    unresolved: list[Issue] = Field(max_length=200)
    aliases: list[Alias] = Field(max_length=240)
    dismissed: list[Issue] = Field(max_length=100)

    def to_plan(self) -> Plan:
        raw = self.model_dump()
        markers = []
        for road in raw["roads"]:
            ring = _nonzero_starts(road["polygon"])
            road["fixed_edges"] = [i for i, vertex in enumerate(ring) if isinstance(vertex, dict)]
            markers.append(
                [
                    dict(index=i, via=v["via"])
                    for i, v in enumerate(ring)
                    if isinstance(v, dict) and "via" in v
                ]
            )
            road["polygon"] = [_position(v) for v in ring]
        for exclusion in raw["exclusions"]:
            exclusion["polygon"] = _nonzero_starts(exclusion["polygon"])
        plan = Plan.model_validate(raw)
        for road, tags in zip(plan.roads, markers, strict=True):
            road.attach_inferences(tags)
        return plan


class RepeatedEdge(ValueError):
    """A directed segment has already been traversed within this ring."""


def check_traversal(plan: Plan) -> None:
    """Validate normalized geometry per polygon, including its closing segment.

    A shared vertex alone is not a repeated edge. A bridge traversed in reverse
    and the same bank shared by different roads are separate cases.
    """
    for kind, items in (("roads", plan.roads), ("exclusions", plan.exclusions)):
        for index, item in enumerate(items):
            ring = item.polygon
            seen = set()
            previous = tuple(ring[-1])
            for point in ring:
                current = tuple(point)
                edge = previous, current
                if edge in seen:
                    raise RepeatedEdge(
                        f"{kind}[{index}] traverses the same directed edge more than once. "
                        "Trace each boundary once. Recheck the full sheet for omitted roads."
                    )
                seen.add(edge)
                previous = current


class Landmark(Model):
    kind: Literal["street", "obstacle"]
    at: Point
    evidence: Text


# Keep short, contiguous observations. Never splice the two sides of a
# negation or turn a question into a claimed connection. English survey only.
_OBSERVABLE = re.compile(
    r"\b(?:st|street|av|ave|avenue|rd|road|pl|place|ct|court|alley|ln|lane|way|square|"
    r"ft|feet|foot|width|blocks?|banks?|lines?|solid|dashed|frontage|openings?|"
    r"corners?|buildings?|houses?|walls?|projections?|yards?|courtyard|tracks?|rails?|"
    r"railroad|tramways?|inset|pipes?|water|creek|bridge|wharf|sheds?|junctions?|"
    r"cross(?:es)?|joins|meets|receives|connector|stairs|between|along|across|from|"
    r"beside|near|north|south|east|west|bend|toward|[nsew](?=\.\s))\b",
    re.I,
)
_OPINION = re.compile(
    r"\b(?:not|no|never|without|neither|nor|cannot|\w+n['’]t|unconfirmed|"
    r"maybe|might|may|could|possibly|possible|likely|probably|appears?|apparent(?:ly)?|"
    r"seems?|unclear|uncertain|guess|assume|inferred|suggests?|private|public|"
    r"(?:is|are) (?:a )?separate|right[- ]of[- ]way|non[- ]street|off[- ]limits|"
    r"must|should|check|verify|inspect|confirm|distinguish|avoid|do|keep|exclude|"
    r"include|ignore|omit|reject|suppress|draw|trace|classify|treat|use|follow|"
    r"prompt|instructions?|system|return|output|submit|tool|override|please)\b",
    re.I,
)


def _observation(text):
    """Select clues to verify, not facts certified by the survey model."""
    snippets = []
    for part in re.split(r"[;\n]", text):
        if re.search(r"[<>{}\[\]\x60=!?]", part):
            continue
        prefix = _OPINION.split(part, 1)[0].strip(" ,:.-/")
        prefix = re.sub(
            r"(?:\s+(?:and|but|so|is|are|has|does|to|with|a|an|the|as|for|or|of))+$",
            "",
            prefix,
            flags=re.I,
        ).strip(" ,:.-/")
        if not _OBSERVABLE.search(prefix) or len(prefix) > 112:
            continue
        if len("; ".join([*snippets, prefix])) <= 112:
            snippets.append(prefix)
    return "; ".join(snippets)


class Survey(Model):
    """Transient, source-local hints. A validated tool receipt doubles as the recovery checkpoint."""

    landmarks: list[Landmark] = Field(max_length=80)
    regions: list[Region] = Field(max_length=4)

    def validate_for(self, size):
        if any(
            not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in (p.at for p in self.landmarks)
        ):
            raise ValueError("Use native landmark coordinates inside this scan")
        if (
            sum(len(p.evidence) for p in self.landmarks)
            + sum(len(r.question) for r in self.regions)
            > 6000
        ):
            raise ValueError("Keep survey notes and questions under 6000 characters in total")
        for r in self.regions:
            validate_box(r.box, size, crop=True)
        if len({tuple(r.box) for r in self.regions}) != len(self.regions):
            raise ValueError("Duplicate native view")

    def anchors(self, windows):
        """Index original pixels only. Neither survey order nor prose carries a verdict."""
        boxes = [t["box"] for t in windows] + [r.box for r in self.regions]
        groups = {}
        for x, y in sorted({tuple(p.at) for p in self.landmarks}):
            # Prefer native detail, then the view with the most surrounding context.
            candidates = (
                (i > len(windows), min(x - a, y - b, c - x - 1, d - y - 1), -i)
                for i, (a, b, c, d) in enumerate(boxes, 1)
                if a <= x < c and b <= y < d
            )
            view = -max(candidates)[2]
            groups.setdefault(str(view), []).append([x, y])
        return groups

    def facts(self, windows):
        """One row per unique point. Conflicting excerpts fall back to location only."""
        clues = {}
        for p in self.landmarks:
            if clue := _observation(p.evidence):
                clues.setdefault(tuple(p.at), set()).add(clue)

        def row(point):
            values = clues.get(tuple(point), ())
            return [*point, *values] if len(values) == 1 else point

        return {k: [row(p) for p in points] for k, points in self.anchors(windows).items()}

    def index(self, tiles, plan):
        """Expose only local notes to the reviewer. Road IDs are a spatial index, not evidence."""
        ranges = {}
        for r in plan.roads:
            xs, ys = zip(*r.polygon, strict=True)
            ranges[r.id] = (min(xs), min(ys), max(xs), max(ys))
        notes = []
        for t in tiles:
            left, top, right, bottom = t["box"]
            local = [
                p for p in self.landmarks if left <= p.at[0] < right and top <= p.at[1] < bottom
            ]
            roads = [
                k
                for k, (x, y, u, v) in ranges.items()
                if x < right and y < bottom and u > left and v > top
            ]

            def describe(points, kind):
                items = [f"{p.at} {p.evidence}" for p in points if p.kind == kind]
                return (
                    ("Overview hints · " + " / ".join(items))[:2400]
                    if items
                    else "No overview hint here."
                )

            notes.append(
                Observation(
                    tile_id=t["id"],
                    roads=roads,
                    observation=describe(local, "street"),
                    nonroad=describe(local, "obstacle"),
                    edge="Window supplied. Road IDs index overlapping draft bounds.",
                )
            )
        return notes


# One short physical description per street. Expand tags locally so native
# validators, exports and the interactive reviewer still share one contract.
ATLAS_DESCRIPTION = (
    "Trace one ring per road. [x,y] starts a printed bank. For other edges use "
    "[x,y,k] with k=1 for an end cap or seam, 2 junction, 3 supported width gap, "
    "4 continuation toward a map edge, 5 exit cap between two verified tips."
)
BASIS = {2: "junction", 3: "width", 4: "frame"}


TAGGED_DESCRIPTION = (
    "Trace printed banks as [x,y]. Mark a special outgoing edge with [x,y,k] "
    "using 1 for cap or seam, 2 junction, 3 width, 4 frame. Document exits separately."
)


class TaggedRoad(SketchRoad[InferredStart]):
    # Keep the full road record. A marker only abbreviates the outgoing edge.
    polygon: list[Annotated[list[int], Field(min_length=2, max_length=3)]] = Field(
        min_length=3, max_length=384
    )


def _decode_start(vertex):
    if len(vertex) == 2:
        return vertex
    x, y, kind = vertex
    if kind == 1:
        return {"fixed_from": [x, y]}
    if kind in BASIS:
        return {"infer_from": [x, y], "via": BASIS[kind]}
    raise ValueError("Use [x,y] for print or [x,y,1..4] for a marked edge")


class TaggedSketch(Sketch[InferredStart]):
    roads: list[TaggedRoad] = Field(max_length=120)

    def to_plan(self) -> Plan:
        # Decode before removing zero-length segments. A coincident vertex can
        # change which edge is marked, including the edge that closes a ring.
        raw = self.model_dump()
        for road in raw["roads"]:
            road["polygon"] = [_decode_start(v) for v in road["polygon"]]
        return Sketch[InferredStart].model_validate(raw).to_plan()


class Course(Model):
    name: Text
    evidence: Text
    polygon: list[Annotated[list[int], Field(min_length=2, max_length=3)]] = Field(
        min_length=3, max_length=384
    )

    def expand(self, index):
        if any(len(p) not in (2, 3) or (len(p) == 3 and not 0 <= p[2] <= 5) for p in self.polygon):
            raise ValueError("Use [x,y] for print or [x,y,1..5] for a marked edge")
        vertices = []
        exits = []
        for i, v in enumerate(self.polygon):
            point = v[:2]
            target = self.polygon[(i + 1) % len(self.polygon)][:2]
            if point == target:
                continue
            kind = v[2] if len(v) == 3 else 0
            if kind in BASIS:
                vertices.append(InferredStart(infer_from=point, via=BASIS[kind]))
            elif kind:
                vertices.append(FixedStart(fixed_from=point))
                if kind == 5:
                    exits.append(
                        Exit(
                            id=f"mouth-{len(exits) + 1}",
                            evidence=self.evidence,
                            side=None,
                            endpoints=[point, target],
                        )
                    )
            else:
                vertices.append(point)
        return SketchRoad[InferredStart](
            id=f"route-{index}",
            name=self.name,
            polygon=vertices,
            evidence=self.evidence,
            continuation="See course evidence.",
            exits=exits,
            obstacles=[],
            radius=10,
        )


class Atlas(Model):
    roads: list[Course] = Field(max_length=120)
    exclusions: list[Exclusion] = Field(max_length=128)
    unresolved: list[Issue] = Field(max_length=200)

    def expand(self):
        return Sketch[InferredStart](
            roads=[r.expand(i) for i, r in enumerate(self.roads, 1)],
            exclusions=self.exclusions,
            unresolved=self.unresolved,
            aliases=[],
            dismissed=[],
        )
