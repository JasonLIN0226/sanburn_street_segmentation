"""Offline request-size check using the actual compact view builder and no model or labels."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

from PIL import Image

from streetops.agent import VisionAgent
from streetops.contracts import tiles, trim_windows
from streetops.masks import json_bytes
from streetops.provider import count_views


class ViewMeter:
    """Measure just the caption and pixel pairs. An empty selection excludes optional detail views."""

    def __init__(self):
        self.original = self.probe = self.views = 0

    def call(self, step, instructions, content, *args, **kwargs):
        survey = step == "survey.0"
        start = 0 if survey else 1
        for i in range(start, len(content), 2):
            pair = [part.copy() for part in content[i : i + 2]]
            self.original += len(json_bytes(pair))
            self.views += count_views(pair)
            self.probe += len(json_bytes(pair))
        if survey:
            return dict(name="remember_map", arguments=dict(landmarks=[], regions=[]))
        return dict(
            name="trace_map",
            arguments=dict(roads=[], aliases=[], dismissed=[], exclusions=[], unresolved=[]),
        )


def measure(scan: Image.Image):
    """Prove two-dimensional coverage on a rectangular grid and measure source payloads."""
    windows = tiles(*scan.size)
    if len(windows) > 12:
        return dict(compact=False, tiles=len(windows))
    trimmed = trim_windows(windows)
    intervals = []
    for axis, length in enumerate(scan.size):
        spans = sorted({tuple(t["box"][axis::2]) for t in trimmed})
        if (
            spans[0][0] != 0
            or spans[-1][1] != length
            or any(a[1] - b[0] != 192 for a, b in pairwise(spans))
        ):
            raise ValueError("Coverage or overlap changed")
        intervals.append(spans)
    if {tuple(t["box"]) for t in trimmed} != {
        (x, y, u, v) for x, u in intervals[0] for y, v in intervals[1]
    }:
        raise ValueError("Missing window")

    def run(trim):
        meter = ViewMeter()
        VisionAgent(
            scan, meter, lambda *args: None, lambda: None, memory="lean", trim_overlap=trim
        ).compact()
        if meter.views != 1 + len(windows):
            raise ValueError("Unexpected source views")
        return meter

    def area(items):
        return sum((x1 - x) * (y1 - y) for x, y, x1, y1 in (t["box"] for t in items))

    base, cut = run(False), run(True)
    return dict(
        compact=True,
        tiles=len(windows),
        views=base.views,
        native=scan.width * scan.height,
        before=area(windows),
        after=area(trimmed),
        original_twice=base.original * 2,
        probes_only=base.original + base.probe,
        probes_trim=cut.original + cut.probe,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scans", type=Path, nargs="+")
    totals = dict(compact=0, staged=0)
    for path in cli.parse_args().scans:
        with Image.open(path) as scan:
            tiles(*scan.size)
            row = measure(scan.convert("RGB"))
        if not row.pop("compact"):
            totals["staged"] += 1
            continue
        totals["compact"] += 1
        for k, v in row.items():
            totals[k] = totals.get(k, 0) + v
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
