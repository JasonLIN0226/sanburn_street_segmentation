"""Reproducible local topology stress test on generated masks, with no provider or GT.

This tests the geometry decision *after* proposal and semantic selection. Both
policies see the same raster. Source semantics and real-world F1 are out of scope.
"""

import argparse
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from streetops import topology
from streetops.stencil import _intact

SEED = 290028


def examples(rng):
    """Keep the two mouths fixed in the local frame, vary widths, walls and rotation."""
    size = 320
    y = 160
    r = int(rng.integers(12, 29))
    lo, hi = y - r, y + r + 1
    start = int(rng.integers(95, 117))
    end = int(rng.integers(205, 225))
    old = np.zeros((size, size), np.uint8)
    old[lo:hi, 40:start] = 255
    new = old.copy()
    new[lo:hi, start:end] = 255
    faces = [[[x, lo], [x, hi - 1]] for x in (start, end)]
    yield "extension", True, old, new, faces[:1]
    old = old.copy()
    old[lo:hi, end:280] = 255
    new |= old
    yield "gap", True, old, new, faces
    a = old.copy()
    a[58:256, end : end + 30] = 255
    yield "T", True, a, new | a, faces
    a[67:250, start - 30 : start] = 255
    yield "junction_pair", True, a, new | a, faces
    a[232:250, start - 20 : end + 20] = 255
    yield "close_loop", True, a, new | a, faces
    yield "open_loop", False, new | a, a, None
    lateral = old.copy()
    lateral[55:lo, 139:181] = 255
    yield "side_join", False, lateral, new | lateral, faces
    yield "unplanned_join", False, old, new, faces[:1]
    detached = old.copy()
    detached[lo:hi, start + 14 : end - 12] = 255
    yield "detached", False, old, detached, faces
    thin = new.copy()
    thin[lo : hi - 2, 145:179] = 0
    yield "narrow_join", False, old, thin, faces
    yield "narrow_cut", False, new, thin, None
    frontage = new.copy()
    frontage[lo : lo + r // 2, 93:153] = 0
    yield "frontage", True, new, frontage, None
    cross = new.copy()
    cross[50:265, 140:181] = 255
    cut = cross.copy()
    cut[lo - 18 : hi + 18, 122:202] = 0
    yield "split_cross", False, cross, cut, None
    notch = cross.copy()
    notch[lo - 3 : lo + r // 2, 117:147] = 0
    yield "intersection_corner", True, cross, notch, None


def measure(count, seed=SEED):
    if count < 1:
        raise ValueError("Use at least one repetition")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    outcomes = defaultdict(Counter)
    decisions = defaultdict(Counter)
    for _ in range(count):
        angle = float(rng.uniform(-180, 180))
        rotation = cv2.getRotationMatrix2D((160, 160), angle, 1)
        for key, safe, before, after, ports in examples(rng):
            old, new = (
                cv2.warpAffine(v, rotation, (320, 320), flags=cv2.INTER_NEAREST)
                for v in (before, after)
            )
            if ports:
                rotated = np.rint(np.float64(ports) @ rotation[:, :2].T + rotation[:, 2]).astype(
                    int
                )
                prior = (
                    cv2.connectedComponents(new, connectivity=8)[0]
                    <= cv2.connectedComponents(old, connectivity=8)[0]
                )
                reason = topology.join(old, new, rotated)
            else:
                prior = _intact(old, new)
                reason = topology.cut(old, new)
            status = "safe" if safe else "unsafe"
            for method, allow in (("baseline", prior), ("guarded", reason is None)):
                outcomes[method][status] += 1
                outcomes[method][status + "_allowed"] += int(allow)
            decisions[key]["expected_allow" if safe else "expected_block"] += 1
            decisions[key][reason or "allowed"] += 1
    return dict(seed=seed, repetitions=count, results=dict(outcomes), by_scenario=dict(decisions))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    print(json.dumps(measure(args.repetitions, args.seed), indent=2, sort_keys=True))
