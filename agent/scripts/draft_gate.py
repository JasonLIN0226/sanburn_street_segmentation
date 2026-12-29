"""Offline, paired development gate. Read sealed scores, never call a model."""

from __future__ import annotations

import hashlib
import math
from statistics import fmean

import cv2
import numpy as np

from scripts.grade_exits import evaluate
from scripts.grade_material import material_errors, reference_scope
from scripts.score_interior import weighted_interior
from streetops.masks import binary, fingerprint, validate_size
from streetops.sketch import Atlas, InferredStart, Sketch, TaggedSketch, check_traversal


def _submitted(calls, events, memory):
    """Rasterize the first submitted polygons, before snapping, review or repair.

    Use ledger order. A rejected first submission must not silently turn into a
    good draft by selecting the last validated answer.
    """
    formats = {
        "geometry": Sketch[InferredStart],
        "ranked_geometry": Sketch[InferredStart],
        "network_index": Atlas,
        "anchored_geometry": TaggedSketch,
        "efficient_geometry": TaggedSketch,
        "bank_geometry": TaggedSketch,
        "bounded_geometry": TaggedSketch,
        "strip_geometry": TaggedSketch,
    }
    submissions = [c for c in calls if (c.get("result") or {}).get("name") == "submit_roads"]
    if memory not in formats or not submissions:
        raise ValueError("Missing initial submission or unknown format")
    first = submissions[0]
    args = first["result"]["arguments"]
    proof = dict(step=first["step"], tool="submit_roads", input_sha256=fingerprint(args))
    if first["state"] != "done" or not any(
        e["kind"] == "tool_valid" and e["data"] == proof for e in events
    ):
        raise ValueError("First submission was rejected or lacks a matching receipt")
    sketch = formats[memory].model_validate(args)
    plan = (sketch.expand() if isinstance(sketch, Atlas) else sketch).to_plan()
    return plan


def region_plan(
    calls, events, source, *, flexible=False, local=False, barriers=False, confirm_cuts=False
):
    """Recover the first local geometry from matching source and tool receipts."""
    from streetops.corridors import corridors
    from streetops.perception import survey
    from streetops.region_memory import geometry_hashes, resolve, windows

    def one(kind):
        rows = [e["data"] for e in events if e["kind"] == kind]
        if len(rows) != 1:
            raise ValueError("Missing or ambiguous " + kind + " receipt")
        return rows[0]

    attempts = [c for c in calls if c["step"] == "perception.0"]
    if len(attempts) != 1 or attempts[0]["state"] != "done":
        raise ValueError("Missing region decision")
    response = attempts[0]["result"]
    args = response["arguments"]
    proof = dict(step="perception.0", tool="resolve_regions", input_sha256=fingerprint(args))
    if response["name"] != proof["tool"] or not any(
        e["kind"] == "tool_valid" and e["data"] == proof for e in events
    ):
        raise ValueError("Unvalidated region decision")
    q = corridors(source) if flexible or local else survey(source)
    observed = one("perception")
    if observed.get("confirm_cuts", False) is not confirm_cuts or (confirm_cuts and not barriers):
        raise ValueError("Changed local edit policy for cut confirmation")
    if observed.get("barriers", False) is not barriers or (barriers and not local):
        raise ValueError("Changed local edit policy")
    if observed.get("local_edits", False) is not local:
        raise ValueError("Changed local edit policy")
    if local:
        q.local_edits = True
        q.barriers = barriers
        q.confirm_cuts = confirm_cuts
    digest = geometry_hashes(q)
    if digest != observed["geometry"]:
        raise ValueError("Changed local geometry")
    regions = list(q.regions())
    boxes = windows(q, regions)
    if regions != observed["regions"] or fingerprint(boxes) != fingerprint(observed["windows"]):
        raise ValueError("Changed region mapping")
    plan = resolve(q, regions, boxes, args)[0]
    if not (
        fingerprint(plan.model_dump())
        == one("regions_resolved")["plan_sha256"]
        == one("geometry_review")["draft_sha256"]
    ):
        raise ValueError("Changed region draft")
    return plan


def first_mask(calls, events, memory, size, *, source=None):
    """Rasterize before snapping, review or repair, with a verified first receipt."""
    if memory in (
        "region_geometry",
        "corridor_geometry",
        "local_corridors",
        "barrier_corridors",
        "confirmed_corridors",
    ):
        if any(e["kind"] == "perception_fallback" for e in events):
            memory = "bounded_geometry"
        elif source is None or size != source.size:
            raise ValueError("Need original source for region geometry")
    plan = (
        region_plan(
            calls,
            events,
            source,
            flexible=memory == "corridor_geometry",
            local=memory in ("local_corridors", "barrier_corridors", "confirmed_corridors"),
            barriers=memory in ("barrier_corridors", "confirmed_corridors"),
            confirm_cuts=memory == "confirmed_corridors",
        )
        if memory
        in (
            "region_geometry",
            "corridor_geometry",
            "local_corridors",
            "barrier_corridors",
            "confirmed_corridors",
        )
        else _submitted(calls, events, memory)
    )
    check_traversal(plan)
    if not any(
        e["kind"] == "geometry_review"
        and e["data"]["draft_sha256"] == fingerprint(plan.model_dump())
        for e in events
    ):
        raise ValueError("Mismatch with the plan entering review")
    w, h = size
    validate_size(w, h)
    mask = np.zeros((h, w), np.uint8)
    for rings, fill in ((plan.roads, 255), (plan.exclusions, 0)):
        for ring in rings:
            if any(not (0 <= x <= w and 0 <= y <= h) for x, y in ring.polygon):
                raise ValueError("Outside the original scan")
            cv2.fillPoly(mask, [np.int32(ring.polygon)], fill)
    return mask


def measure(source, mask, truth, void, owner, roads, *, fixed, hard):
    """Grade one native mask against the frozen road support and building boxes.

    Return the report and signed difference grid. Load references only after
    inference. Each probe is a half-open rectangle in the original scan.
    """
    pred, gt, waived = map(binary, (mask, truth, void))
    scope = reference_scope(owner, roads)
    base, delta = evaluate(pred, gt, waived, owner, roads, tolerance=15)
    stats = weighted_interior(pred, gt, waived, delta, owner, len(roads))
    h, w = gt.shape

    def probes(boxes):
        result = []
        for a, b, c, d in boxes:
            if not (0 <= a < c <= w and 0 <= b < d <= h):
                raise ValueError("Probe outside the original scan")
            clip = pred[b:d, a:c]
            result.append(
                dict(
                    box=[a, b, c, d],
                    rate=float(clip.mean()),
                    pixels=int(clip.sum()),
                    area=int(clip.size),
                )
            )
        return result

    def signature(array):
        return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

    return dict(
        source=source,
        reference_gt=signature(gt),
        void=signature(waived),
        assignment=fingerprint([w, h, signature(owner), [r["id"] for r in roads]]),
        stats=stats,
        scope=scope,
        events=material_errors(delta, owner, scope),
        raw=base["supported"],
        fixed=probes(fixed),
        hard=probes(hard),
        roads=[
            dict(id=r["id"], category=r["reason"] or "main", coverage=coverage)
            for r, coverage in zip(scope["segments"], stats["coverage"], strict=True)
        ],
    ), delta


def _rate(x):
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("Expected a finite rate on a labelled street sheet")
    return x


def _signature(record):
    """Treat probe order, main/side assignments and reference changes as breaking."""
    return fingerprint(
        [
            record["source"],
            record["assignment"],
            record["reference_gt"],
            record["void"],
            record["scope"],
            [(r["id"], r["category"], r["coverage"] is None) for r in record["roads"]],
            [[r["box"] for r in record[group]] for group in ("fixed", "hard")],
        ]
    )


def _passed(record):
    return {
        r["id"]
        for r in record["roads"]
        if r["category"] == "main" and r["coverage"] is not None and _rate(r["coverage"]) >= 0.9
    }


def _failures(before, after):
    for kind in ("miss", "extra"):
        if any(e["major"] for e in after["events"][kind]):
            yield "major_" + kind
    if _passed(before) - _passed(after):
        yield "lost_main_coverage"
    for group in ("fixed", "hard"):
        if any(
            _rate(a["rate"]) < 0.10 <= _rate(b["rate"])
            for a, b in zip(before[group], after[group], strict=True)
        ):
            yield "new_" + group + "_hit"


def compare_runs(pairs):
    """Each item is (baseline, candidate). Both contain raw and final native
    reports, a degraded flag and the complete billed cost in nanodollars.
    A pass permits further validation only. It cannot promote a deployment.
    """
    seen = set()
    failures = []
    scores = {stage: [[], []] for stage in ("raw", "final")}
    costs = [0, 0]
    for pair in pairs:
        before, after = pair
        source = before["raw"]["source"]
        if not source or source in seen:
            raise ValueError("Missing or duplicate sheet")
        seen.add(source)
        reference = _signature(before["raw"])
        for i, run in enumerate(pair):
            if type(run["cost_nusd"]) is not int or run["cost_nusd"] <= 0:
                raise ValueError("A complete positive charge is required")
            costs[i] += run["cost_nusd"]
            if run["degraded"] is not False:
                failures.append(dict(source=source, stage="run", reason="degraded"))
            for stage in scores:
                if _signature(run[stage]) != reference:
                    raise ValueError("Different source, reference, roads or building checks")
                scores[stage][i].append(_rate(run[stage]["stats"]["f1"]))
        for stage in scores:
            for reason in _failures(before[stage], after[stage]):
                failures.append(dict(source=source, stage=stage, reason=reason))
    if not seen:
        raise ValueError("No paired sheets")
    macro = {s: [fmean(v) for v in values] for s, values in scores.items()}
    for stage, (old, new) in macro.items():
        if new < old:
            failures.append(dict(stage=stage, reason="lower_macro_f1"))
    cheaper = costs[1] < costs[0]
    return dict(
        sheets=len(seen),
        macro_f1=macro,
        cost_nusd=costs,
        quality_pass=not failures,
        failures=failures,
        cheaper=cheaper,
        pass_gate=not failures and cheaper,
    )
