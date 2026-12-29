"""V2.1 survey. Remember visible banks and follow up unresolved source regions."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .contracts import Box, Id, Model, Observation, Point, Text, prior_detail, validate_box

SURVEY = """Record one observation per displayed tile. While the tile is open, measure each
street in native sheet [x,y], applying the display scale and crop offset. Give each road
its stable id. Trace the two printed outer banks separately in bank_a and bank_b in
the same travel direction. Save visible endpoints, mouth corners and genuine bends.
Keep straight spans sparse. Never invent a matching point on a hidden or off-tile bank:
leave missing evidence empty. Use observation for a short account of what supports
the geometry and what remains unclear, without copying coordinates into prose.

For a materially uncertain bank, bend, junction or end, set check_box to the tight
native rectangle around the doubtful part and its supporting banks. Include the far
end in doubt, not just the entrance. Otherwise use null. After the tile survey, inspect
pending_checks with view_source_details. Fit each box fully inside one close view;
group nearby questions only when each stays legible. Keep a question open if still
uncertain. Use the recorded points as provisional evidence, correcting them from the
scan where needed. If detail rounds run out, report remaining doubts in unresolved."""


class RoadSurvey(Model):
    id: Id
    bank_a: list[Point] = Field(max_length=64)
    bank_b: list[Point] = Field(max_length=64)
    check_box: Box | None


class TileSurvey(Model):
    tile_id: Id
    roads: list[RoadSurvey] = Field(max_length=100)
    observation: Text
    nonroad: Text
    edge: Text

    def note(self):
        # Keep the existing inventory/export contract. The full survey stays in
        # the original tool call and in the source-only cold recovery history.
        return Observation(roads=[r.id for r in self.roads], **self.model_dump(exclude={"roads"}))


class SurveyBatch(Model):
    observations: Annotated[list[TileSurvey], Field(min_length=1, max_length=4)]

    def validate_windows(self, tiles, size):
        for tile in self.observations:
            x, y, u, v = tiles[tile.tile_id]
            for road in tile.roads:
                if road.check_box is not None:
                    validate_box(road.check_box, size)
                elif not (road.bank_a or road.bank_b):
                    raise ValueError(f"{tile.tile_id} {road.id}: supply evidence or a check box")
                for i, j in road.bank_a + road.bank_b:
                    if not (x <= i <= u and y <= j <= v):
                        raise ValueError(
                            f"{tile.tile_id} {road.id}: [{i},{j}] outside the displayed tile "
                            f"{[x, y, u, v]}. Use native coordinates for visible banks only."
                        )


class SurveyMemory:
    """One scan, one ledger of targets. Exposure does not certify semantic correctness."""

    def __init__(self):
        self.pending = {}
        self.points = set()
        self.paired = 0

    def record(self, batch):
        for tile in batch.observations:
            for road in tile.roads:
                self.points.update(map(tuple, road.bank_a + road.bank_b))
                self.paired += int(bool(road.bank_a and road.bank_b))
                if road.check_box is not None:
                    box = tuple(road.check_box)
                    self.pending.setdefault(box, set()).add(road.id)

    def receipt(self, remaining):
        if not self.pending:
            return {}
        key = "pending_checks" if remaining else "unseen_at_limit"
        return {key: [dict(roads=sorted(ids), box=list(b)) for b, ids in self.pending.items()]}

    def exposed(self, regions):
        boxes = [r.box for r in regions]
        for target in list(self.pending):
            if prior_detail(target, boxes) is not None:
                del self.pending[target]
