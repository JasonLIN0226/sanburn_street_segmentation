"""Isolate a kernel substitution on one archived, native sheet with no model calls.

Both arms use the same in-memory image, inventory, renderer and QA. No warm edge cache.
Legacy path transcribed from f74d710 workflow/src/corridor.py under the MIT License.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from streetops import render as engine
from streetops.artifacts import DEMO_PLAN, DEMO_SOURCE, EXAMPLE
from streetops.config import workflow_version
from streetops.contracts import load_inventory
from streetops.masks import digest, load_mask

ROOT = Path(__file__).resolve().parents[1]


def legacy_path(cost):
    n, k = cost.shape
    back = np.zeros((n, k), np.int8)
    prev = cost[0].copy()
    for t in range(1, n):
        shifts = np.stack(
            [np.r_[np.inf, prev[:-1]] + 0.18, prev, np.r_[prev[1:], np.inf] + 0.18], axis=0
        )
        parent = np.argmin(shifts, axis=0)
        back[t] = parent.astype(np.int8) - 1
        prev = shifts[parent, np.arange(k)] + cost[t]
    p = np.empty(n, np.int32)
    p[-1] = np.argmin(prev)
    for t in range(n - 1, 0, -1):
        p[t - 1] = p[t] + int(back[t, p[t]])
    return p


def benchmark(repeats):
    if not 2 <= repeats <= 30:
        raise ValueError("Use 2–30 matched pairs")
    cv2.setNumThreads(2)
    scan = EXAMPLE / "camden.jpg"
    plan = EXAMPLE / "inventory.json"
    if digest(scan) != DEMO_SOURCE or digest(plan) != DEMO_PLAN:
        raise ValueError("Wrong benchmark inputs")
    with Image.open(scan) as file:
        im = file.convert("RGB")
    ref = load_mask(ROOT / "tests/camden-reference.png")
    inventory = load_inventory(json.loads(plan.read_bytes()), im.size)
    versions = {"legacy": legacy_path, "preallocated": engine.path}
    times = {v: [] for v in versions}
    expected = None
    for i in range(repeats + 1):
        for name in list(versions)[:: 1 if i % 2 else -1]:
            with patch.object(engine, "path", versions[name]):
                t = time.perf_counter()
                mask, alerts, roads = engine.render(im, inventory)
                elapsed = time.perf_counter() - t
            diff = int(np.count_nonzero((mask > 0) != ref))
            if diff:
                raise RuntimeError(f"{name} unexpected pixel differences: {diff}")
            if expected and expected != (alerts, roads):
                raise RuntimeError("QA metadata differs")
            expected = (alerts, roads)
            if i:
                times[name].append(round(elapsed, 6))
    median = {key: statistics.median(data) for key, data in times.items()}
    return dict(
        sheet="NJ_CAMDEN_1885_06_0016",
        benchmark="render-only, no cache, kernel substitution",
        date=datetime.now(UTC).isoformat(),
        clock="perf_counter seconds",
        environment={
            "platform": platform.system() + " " + platform.release(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "threads": cv2.getNumThreads(),
        },
        upstream="f74d710b92440fc638299cd73f0af5768e562015",
        workflow=workflow_version(),
        source_sha256=DEMO_SOURCE,
        inventory_sha256=DEMO_PLAN,
        reference_sha256=digest(ROOT / "tests/camden-reference.png"),
        pixels=ref.size,
        foreground=int(ref.sum()),
        delta_pixels=0,
        output_pixel_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        roads=len(roads),
        alerts=len(alerts),
        tiles=len(inventory["tiles"]),
        warmup_per_arm=1,
        pairs=repeats,
        order="legacy first on odd pairs, preallocated first on even pairs",
        seconds=times,
        median_s=median,
        ratio_medians=median["legacy"] / median["preallocated"],
        relative_reduction=1 - median["preallocated"] / median["legacy"],
        api_requests=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    text = json.dumps(benchmark(a.pairs), indent=2) + "\n"
    if a.out:
        a.out.write_text(text)
    print(text)
