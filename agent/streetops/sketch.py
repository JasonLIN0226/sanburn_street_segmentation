"""Large-sheet tool input. Bind each fixed segment to its actual starting vertex."""

from pydantic import Field

from .contracts import Alias, Basis, Exclusion, Exit, Id, Issue, Model, Plan, Point, Radius, Text

SKETCH_DESCRIPTION = (
    'Trace a printed bank with [x,y], a contextual link with {"infer_from":[x,y],'
    '"via":"junction"} (or "width", "frame"), a cap with {"fixed_from":[x,y]}.'
)


class FixedStart(Model):
    fixed_from: Point


class InferredStart(Model):
    infer_from: Point
    via: Basis


class SketchRoad(Model):
    id: Id
    name: Text
    polygon: list[Point | FixedStart | InferredStart] = Field(min_length=3, max_length=384)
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


class Sketch(Model):
    roads: list[SketchRoad] = Field(max_length=120)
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
