"""Large-sheet tool input. Bind each fixed segment to its actual starting vertex."""

from pydantic import Field

from .contracts import Alias, Exclusion, Exit, Id, Issue, Model, Plan, Point, Radius, Text


class FixedStart(Model):
    fixed_from: Point


class SketchRoad(Model):
    id: Id
    name: Text
    polygon: list[Point | FixedStart] = Field(min_length=3, max_length=384)
    evidence: Text
    continuation: Text
    obstacles: list[Text] = Field(max_length=100)
    exits: list[Exit] = Field(max_length=48)
    radius: Radius


class Sketch(Model):
    roads: list[SketchRoad] = Field(max_length=120)
    exclusions: list[Exclusion] = Field(max_length=128)
    unresolved: list[Issue] = Field(max_length=200)
    aliases: list[Alias] = Field(max_length=240)
    dismissed: list[Issue] = Field(max_length=100)

    def to_plan(self) -> Plan:
        raw = self.model_dump()
        for road in raw["roads"]:
            ring = road["polygon"]
            road["fixed_edges"] = [i for i, vertex in enumerate(ring) if isinstance(vertex, dict)]
            road["polygon"] = [v["fixed_from"] if isinstance(v, dict) else v for v in ring]
        return Plan.model_validate(raw)
