"""Reproduce the synthetic A32.1 study with PYTHONPATH=. python tests/check_bank_stress.py."""

import random

import cv2
import numpy as np
from PIL import Image
from test_bank_alignment import block
from test_material import scene

from streetops import material


def scenarios():
    """Reproduce the fixed sequence, including draws unused by the two veto controls."""
    rng = random.Random(20261228)
    for kind in ("frontage", "incomplete", "reserved", "veto"):
        for _ in range(24):
            options = dict(
                angle=rng.randint(-175, 175),
                depth=rng.choice([72, 86, 100, 116, 137]),
                segments=rng.choice([1, 3, 7, 15, 26, 36]),
                scale=rng.choice([0.68, 0.82, 0.95, 1.1, 1.23]),
                flip=rng.choice([False, True]),
                shift=rng.randint(-114, 114),
            )
            if kind == "frontage":
                options["mark"] = rng.choice([None, None, "parallel"])
            elif kind == "incomplete":
                options["gap"] = rng.choice([24, 32, 48, 72])
            else:
                options = dict(
                    shift=rng.randint(-136, 168), turn=rng.randint(0, 3), offset=rng.randint(18, 58)
                )
            yield kind, options


def fixture(kind, options):
    if kind in {"frontage", "incomplete"}:
        image, draft, roads, truth = block(**options)
        protected = np.zeros_like(draft)
        if kind == "incomplete":
            # Keep the unprinted driveway open, including the part inside the building strip.
            matrix = cv2.getRotationMatrix2D((780, 780), options["angle"], options["scale"])
            matrix[:, 2] += draft.shape[0] / 2 - 780
            x, half, y = 780 + options["shift"], options["gap"] / 2, 1000 + options["depth"]
            corners = np.float64([[x - half, 990], [x + half, 990], [x + half, y], [x - half, y]])
            transformed = np.int32(np.rint(corners @ matrix[:, :2].T + matrix[:, 2]))
            cv2.fillPoly(protected, [transformed], 255)
            protected &= draft
            truth |= protected
        return image, draft, roads, truth, protected, [], []
    rgb, draft, _ = scene(shift=options["shift"])
    x, y = 290 + options["shift"], 583
    truth = draft.copy()
    truth[y : y + 133, x : x + 253] = 0
    protected = np.zeros_like(draft)
    protected[y - 18 : y + 142, x - 14 : x + options["offset"] + 1] = 255

    def rotate(a):
        return np.ascontiguousarray(np.rot90(a, options["turn"]))

    rgb, draft, truth, protected = map(rotate, (rgb, draft, truth, protected))
    boundaries, _ = cv2.findContours(protected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert len(boundaries) == 1
    rings = [boundaries[0].reshape(-1, 2).tolist()]
    prior, held = (rings, []) if kind == "veto" else ([], rings)
    return Image.fromarray(rgb), draft, dict(roads=[]), truth, protected, prior, held


def measure(kind, options):
    image, draft, roads, truth, protected, prior, held = fixture(kind, options)
    original = draft.copy()
    old, _ = material.inspect(image, draft, roads, prior + held)
    new, records = material.inspect(image, draft, roads, prior, align=True, held=held)
    assert np.array_equal(draft, original) and np.all(new <= original)
    assert cv2.countNonZero(new ^ original) == sum(row["pixels"] for row in records)
    # Ignore a three-pixel raster margin on both sides. Hard locks have no margin.
    kernel = np.ones((7, 7), np.uint8)
    facility = cv2.erode(draft & ~truth, kernel)
    street = cv2.erode(truth, kernel)
    protected &= draft
    if kind == "incomplete":
        protected = cv2.erode(protected, kernel)
    assert not np.any(street & old & ~new), (kind, options)
    assert not np.any(protected & ~new), (kind, options)
    if kind in {"incomplete", "veto"}:
        assert np.array_equal(old, new), (kind, options)
    return cv2.countNonZero(old & facility), cv2.countNonZero(new & facility)


def run():
    cv2.setNumThreads(1)
    groups = {}
    for kind, options in scenarios():
        groups.setdefault(kind, []).append(measure(kind, options))
    print("group cases improved unchanged worse old_extra_px new_extra_px")
    for kind, pairs in groups.items():
        old, new = np.array(pairs).T
        print(
            kind, len(pairs), sum(old > new), sum(old == new), sum(old < new), old.sum(), new.sum()
        )
        assert (new <= old).all()
        if kind in {"frontage", "reserved"}:
            assert (new < old).any()


if __name__ == "__main__":
    run()
