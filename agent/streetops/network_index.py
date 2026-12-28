"""A single source index shared by the tracer and the ranked geometry reviewer."""

from __future__ import annotations

import math

from PIL import Image
from pydantic import Field

from .contracts import Box, Model, Point, check_plan, trim_windows
from .geometry_memory import Section, _ink
from .masks import fingerprint
from .provider import pixels, text
from .ranked_review import RankedGeometryMemory
from .sketch import Survey, check_traversal


class NetworkIndex(Model):
    # A span is two ordered XY points. Never sort them as rectangle bounds.
    spans: list[Box] = Field(max_length=96)
    protected: list[Point] = Field(max_length=64)
    zoom: list[Point] = Field(max_length=4)

    def validate_for(self, size):
        w, h = size
        points = [*self.protected, *self.zoom]
        for x, y, u, v in self.spans:
            if x == u and y == v:
                raise ValueError("A transverse measurement needs two distinct banks")
            points.extend(((x, y), (u, v)))
        if any(not (0 <= x < w and 0 <= y < h) for x, y in points):
            raise ValueError(f"Use native [x,y] points inside {w} x {h}, upper bounds exclusive")


def detail_boxes(centers, size):
    """Clamp before deduplication. Retain the higher priority of overlapping views."""
    w, h = size
    side = 1024
    chosen = []
    for x, y in centers:
        a = max(0, min(x - side // 2, w - side))
        b = max(0, min(y - side // 2, h - side))
        box = [a, b, min(w, a + side), min(h, b + side)]
        area = (box[2] - a) * (box[3] - b)
        for left, top, right, bottom in chosen:
            overlap = max(0, min(right, box[2]) - max(left, a)) * max(
                0, min(bottom, box[3]) - max(top, b)
            )
            if overlap * 2 >= area and left <= x < right and top <= y < bottom:
                break
        else:
            chosen.append(box)
    return chosen


def source_views(agent, windows):
    # Cover the whole source once in reading order, with a uniform integral
    # scale, even at narrow seams. Small one-window sources need no second copy.
    parts = list(agent.index) if len(windows) > 1 else []
    step = 2 if max(agent.source.size) > 1536 else 1
    for tile in windows:
        agent.check()
        box = tile["box"]
        image = agent.source.crop(box)
        if step > 1:
            size = tuple(math.ceil(k / step) for k in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        parts.extend(pixels(image, dict(box=box, display_wh=list(image.size))))
    parts.append(
        dict(
            text(dict(native_wh=list(agent.source.size), phase="index", scale=step)),
            prompt_cache_breakpoint={"mode": "explicit"},
        )
    )
    return parts


class IndexedGeometryMemory(RankedGeometryMemory):
    def record(self, image, network):
        """Index unique physical spans. Reverse reports must not earn extra votes."""
        self.protected.update(map(tuple, network.protected))
        seen = {}
        checks = []
        for x, y, u, v in network.spans:
            pair = tuple(sorted(((x, y), (u, v))))
            if pair not in seen:
                s = Section(road_id=f"span-{len(seen) + 1}", a=[x, y], b=[u, v])
                seen[pair] = _ink(image, s.a, s.b) + _ink(image, s.b, s.a)
                self.sections.append((s, seen[pair]))
            checks.append(seen[pair])
        return checks

    def trace(self, agent):
        size = agent.source.size
        windows = sorted(trim_windows(agent.tiles), key=lambda w: (w["box"][1], w["box"][0]))
        agent.log("stage", dict(batch=1, total=1, route="compact"), "observe")
        content = source_views(agent, windows)
        network = agent.call(
            "sheet.0",
            "network_index",
            content,
            ["record_network"],
            4096,
            lambda value: value.validate_for(size),
        )
        checks = self.record(agent.source, network)
        agent.log(
            "observed",
            dict(
                ids=[t["id"] for t in windows],
                recorded=len(windows),
                total=len(windows),
                source="supplied_windows",
                image_batch_sha256=fingerprint(content),
            ),
        )
        # Binding the complete index to the logical request keeps recovery
        # independent of socket lifetime. A live continuation omits that copy.
        boxes = detail_boxes(network.zoom, size) if max(size) > 1536 else []
        receipt = dict(
            phase="trace", network=network.model_dump(), ink_support=checks, details=len(boxes)
        )
        content.append(text(receipt))
        if boxes:
            agent.log("details", dict(round=1, remaining=0, regions=boxes))
        for box in boxes:
            agent.check()
            image = agent.source.crop(box)
            content.extend(pixels(image, dict(box=box, display_wh=list(image.size), native=True)))
        agent.log(
            "sheet_memory",
            dict(
                mode=agent.memory,
                sections=len(self.sections),
                paired_ink=sum(n == 2 for _, n in self.sections),
                protected=len(self.protected),
                zoom_requested=len(network.zoom),
                closeups=len(boxes),
                windows=[t["box"] for t in windows],
                sha256=fingerprint(receipt),
            ),
        )
        agent.log("stage", dict(route="compact", candidate=1), "plan")
        # Use a spatial directory of real supplied windows. Span IDs are local
        # measurements, never street labels, coverage verdicts or edit commands.
        directory = Survey(landmarks=[], regions=[])

        def validate(plan):
            check_traversal(plan)
            check_plan(plan, directory.index(windows, plan), size)

        plan = agent.call("sheet.1", "network_index", content, ["submit_roads"], 14336, validate)
        del content
        agent.notes = directory.index(windows, plan)
        return self.finish(agent, plan, validate)
