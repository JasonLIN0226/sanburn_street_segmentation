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


def scan_stress(count=32, seed=290029):
    """Stress source-to-local-fit under oblique sampling, before vote and area cap.

    A clear or flank-only opening should retain both ends. A central obstruction
    permits only a supported prefix. Pixel contact is measured in the known
    filled interior beyond the printed wall. No target reaches the fit function.
    """
    from PIL import Image

    from streetops.reconstruct import rebuild
    from streetops.stencil import Link, footprint

    if count < 1:
        raise ValueError("Use at least one repetition")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    outcomes = defaultdict(Counter)
    for _ in range(count):
        angle = float(rng.uniform(-np.pi, np.pi))
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        width = int(rng.integers(84, 145))
        length = int(rng.integers(295, 339))
        a = np.float64([320, 320]) - 0.5 * (u * length + v * width)
        cap = (a, a + v * width, u, float(width))

        def rect(x, y, dx, dy, a=a, u=u, v=v):
            return np.int32(
                np.rint(
                    a
                    + np.float64([[x, y], [x + dx, y], [x + dx, y + dy], [x, y + dy]])
                    @ np.stack([u, v])
                )
            )

        ring = rect(-12, 0, length + 24, width).tolist()
        old = np.zeros((640, 640), np.uint8)
        for station in (-80, length):
            cv2.fillPoly(old, [rect(station, 0, 80, width)], 255)
        side = rng.choice([True, False])
        shift = int(rng.integers(98, 142))
        w = int(rng.integers(44, 98))
        depth = int(rng.uniform(0.10, 0.24) * width)
        flank = rect(shift, -48 if side else width - depth, w, depth + 48)
        central = rect(length - 101, width * 0.22, 56, width * 0.55)
        for scenario, body, tone in (
            ("clear", None, None),
            ("ink_only", None, None),
            ("coloured_front", flank, (221, 144, 113)),
            ("faded_front", flank, (241, 232, 204)),
            ("central_block", central, (224, 162, 117)),
        ):
            totals = outcomes[scenario]
            totals["examples"] += 1
            image = np.full((640, 640, 3), (245, 239, 225), np.uint8)
            for y in (0, width):
                p, q = rect(-75, y, length + 150, 0)[:2]
                cv2.line(image, p, q, (44, 45, 45), 3)
            if scenario == "ink_only":
                cv2.polylines(image, [rect(shift, 0, 34, width)], True, (53, 51, 47), 1)
                cv2.circle(image, (320, 320), 8, (45, 40, 40), -1)
            if body is not None:
                cv2.fillPoly(image, [body], tone)
                cv2.polylines(image, [body], True, (39, 35, 34), 3)
            fit = rebuild(Image.fromarray(image), old, ring, cap, True)
            # Assess independently on the known synthetic building interior.
            inside = np.zeros_like(old)
            if body is not None:
                cv2.fillPoly(inside, [body], 255)
                inside = cv2.erode(inside, np.ones((9, 9), np.uint8))
            original = footprint(Link("add", "tangent", ring, [], ring), old, np.int32([0, 0]))
            totals["unfitted_hits"] += int((inside & original).any())
            if not fit.polygon:
                totals["held"] += 1
                continue
            edit = Link("add", "tangent", fit.polygon, fit.mouths, ring)
            changed = footprint(edit, old, np.int32([0, 0]))
            if (changed & ~original).any():
                raise AssertionError("Proposal grew outside the envelope")
            reason = topology.join(old, old | changed, fit.mouths)
            totals["fitted_hits"] += int((inside & changed).any())
            if reason:
                totals["held"] += 1
                totals["held_" + reason] += 1
                continue
            touched = bool((inside & changed).any())
            totals["accepted_hits"] += int(touched)
            totals["through"] += int(len(fit.mouths) == 2)
            prefix_expected = scenario == "central_block"
            usable = not touched and ((len(fit.mouths) == 1) == prefix_expected)
            if prefix_expected:
                py, px = np.nonzero(changed)
                far = ((np.stack([px, py], axis=1) - a) @ u).max()
                usable = usable and far < length - 101
            totals["usable"] += int(usable)
    return dict(seed=seed, repetitions=count, by_scenario=dict(outcomes))


def shoulder_stress(count=256, seed=290031):
    """Paired oblique frontage trims and two-pixel necks in the same local frame."""
    from streetops.frontage import _shorter_cut

    if count < 1:
        raise ValueError("Use at least one repetition")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    totals = Counter()
    for _ in range(count):
        matrix = cv2.getRotationMatrix2D((175, 175), float(rng.uniform(-180, 180)), 1)
        width = int(rng.integers(80, 145))
        y = int(rng.integers(77, 113))
        x = int(rng.integers(70, 86))
        mask = np.zeros((350, 350), np.uint8)
        mask[65:232, x:265] = 255
        mask[y : y + 9, x : x + 3] = 0
        old = cv2.warpAffine(mask, matrix, (350, 350), flags=cv2.INTER_NEAREST)
        for key, left, depth in (
            ("shoulder", x + 10, int(rng.integers(135, 185))),
            ("neck", 93, 230),
        ):
            proposed = mask.copy()
            proposed[65:depth, left : left + width] = 0
            new = cv2.warpAffine(proposed, matrix, (350, 350), flags=cv2.INTER_NEAREST)
            endpoints = np.float64([[left, depth - 1, 1], [left + width - 1, depth - 1, 1]])
            wall = np.rint(endpoints @ matrix.T).astype(int)
            reason = topology.cut(old, new)
            totals[key + "_total"] += 1
            if not reason:
                totals[key + "_ok"] += 1
                continue
            totals[key + "_" + reason] += 1
            shorter = _shorter_cut(old, new, wall, (0, 0), ()) if reason == "pinch" else None
            if shorter is None:
                totals[key + "_held"] += 1
                continue
            fitted, _ = shorter
            if (
                np.any(fitted < new)
                or np.any(fitted > old)
                or np.array_equal(old, fitted)
                or topology.cut(old, fitted)
            ):
                raise AssertionError("Invalid cut recovery")
            totals[key + "_recovered"] += 1
    return dict(seed=seed, repetitions=count, results=dict(totals))


def span_stress(count=64, seed=290041):
    """Test a bank with a partial frontage at arbitrary angles and varying contrast."""
    from streetops.frontage import _solid_spans, _wall

    if count < 1:
        raise ValueError("Use at least one repetition")
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    cases = defaultdict(Counter)
    for _ in range(count):
        angle = rng.uniform(-np.pi, np.pi)
        u = np.array([np.cos(angle), np.sin(angle)])
        n = np.array([-u[1], u[0]])

        def point(s, t, u=u, n=n):
            return np.rint([300, 300] + u * s + n * t).astype(np.int32)

        a, b = point(-218, 0), point(218, 0)
        lo, hi = -int(rng.integers(75, 111)), int(rng.integers(75, 111))
        slope = rng.uniform(-0.08, 0.08)
        depth = rng.uniform(32, 70)
        paper = np.array([211, 203, 181]) + rng.integers(-12, 12)
        lab = cv2.cvtColor(np.uint8([[paper]]), cv2.COLOR_RGB2LAB)[0, 0]
        paint = (paper - np.array([12, 41, 27])).tolist()
        stroke = (int(rng.integers(25, 100)),) * 3
        thick = int(rng.integers(2, 7))
        mask = np.zeros((600, 600), np.uint8)
        cv2.fillPoly(mask, [np.array([a, b, point(218, 190), point(-218, 190)])], 255)

        def wall(s, depth=depth, slope=slope, point=point):
            return point(s, depth + slope * s)

        for kind in ("solid", "dash", "ink", "wash", "crossing"):
            out = cases[kind]
            out["trials"] += 1
            rgb = np.full((*mask.shape, 3), paper, np.uint8)
            body = np.array([point(lo, -49), point(hi, -49), wall(hi), wall(lo)])
            if kind != "ink":
                cv2.fillPoly(rgb, [body], paint)
            if kind == "dash":
                for j in range(lo, hi, 23):
                    cv2.line(rgb, wall(j), wall(min(hi, j + 9)), stroke, thick, cv2.LINE_AA)
            elif kind != "wash":
                cv2.line(rgb, wall(lo), wall(hi), stroke, thick, cv2.LINE_AA)
            if kind == "crossing":
                gap = np.array([point(-24, -49), point(24, -49), point(24, 94), point(-24, 94)])
                cv2.fillPoly(rgb, [gap], paper.tolist())
            results = list(_solid_spans(rgb, mask, a, b, 1, 9, lab))
            if not results:
                out["held"] += 1
                continue
            out["fitted"] += 1
            for ring, _ in results:
                tips = np.float64(ring[2:]) - 300
                x = tips @ u
                if (
                    abs(tips @ n - depth - slope * x).max() > 5
                    or x.min() < lo - 4
                    or x.max() > hi + 4
                ):
                    out["outside"] += 1
                if kind == "crossing" and x.min() < 20 and x.max() > -20:
                    out["crossed"] += 1

        # The two long faces can dominate a global fit even with an open
        # passage in the middle. Test that early fit and both local runs.
        out = cases["two_frontages"]
        out["trials"] += 1
        rgb = np.full((*mask.shape, 3), paper, np.uint8)
        for left, right in [(-202, -28), (28, 202)]:
            body = np.array([point(left, -49), point(right, -49), wall(right), wall(left)])
            cv2.fillPoly(rgb, [body], paint)
            cv2.line(rgb, wall(left), wall(right), stroke, thick, cv2.LINE_AA)
        if _wall(rgb, mask, a, b, 1, 9, lab) is not None:
            out["legacy_crossed"] += 1
        if _wall(rgb, mask, a, b, 1, 9, lab, strict=True) is not None:
            out["crossed"] += 1
        sides = set()
        for ring, _ in _solid_spans(rgb, mask, a, b, 1, 9, lab):
            x = (np.float64(ring) - 300) @ u
            if x.max() <= -23:
                sides.add(-1)
            elif x.min() >= 23:
                sides.add(1)
            else:
                out["crossed"] += 1
        out["fitted_sides"] += len(sides)
        if len(sides) == 2:
            out["both"] += 1
    return dict(seed=seed, repetitions=count, by_scenario=dict(cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetitions", type=int, default=64)
    p.add_argument("--seed", type=int, default=SEED)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--scans", action="store_true", help="Run the oblique scan reconstruction drill"
    )
    mode.add_argument("--shoulders", action="store_true", help="Run paired trims and thin necks")
    mode.add_argument(
        "--spans", action="store_true", help="Test partial wall support and interruptions"
    )
    args = p.parse_args()
    run = (
        span_stress
        if args.spans
        else shoulder_stress
        if args.shoulders
        else scan_stress
        if args.scans
        else measure
    )
    print(json.dumps(run(args.repetitions, args.seed), indent=2, sort_keys=True))
