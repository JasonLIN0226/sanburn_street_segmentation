"""Bounded visual reasoning stages. The model can inspect pixels and propose geometry."""

from __future__ import annotations

import hashlib
import time

from opentelemetry import trace
from PIL import Image
from pydantic import ValidationError

from .alignment import align_tips
from .banks import trace_banks
from .config import ROOT, STRATEGIES
from .contracts import (
    Batch,
    Details,
    Plan,
    ReviewBatch,
    Sheet,
    Verdict,
    check_batch,
    check_plan,
    detail_size,
    exact_ids,
    function_tool,
    tiles,
    validate_box,
)
from .exits import review_extensions
from .margins import propose_margins
from .masks import fingerprint
from .provider import ProviderFailure, overview, pixels, text
from .render import alert, overlay, render
from .self_review import REVIEW_TOOLS
from .sketch import SKETCH_DESCRIPTION, Sketch
from .terminals import verify_terminals

TOOLBOX = {
    "record_sheet": (
        Sheet,
        "Submit all supplied tile observations and the complete whole-sheet street inventory.",
    ),
    "record_source_batch": (Batch, "Record one observation per supplied native source tile."),
    "view_source_details": (
        Details,
        "Inspect one to four native source crops. Isolate each unclear opening, bend or last visible tip.",
    ),
    "submit_roads": (Plan, "Submit the entire road geometry, aliases, exclusions and evidence."),
    "record_review_batch": (
        ReviewBatch,
        "Review each supplied source and overlay pair by tile ID.",
    ),
    "review_sheet": (
        Verdict,
        "Record a global review including every listed exit. Human approval remains required.",
    ),
}
TRACER = trace.get_tracer("streetops.agent")


def refine_draft(image, plan, notes):
    """Reconcile an already validated grouped draft using only the same scan."""
    aligned_plan, aligned = align_tips(image, plan, notes)
    reviewed, held = review_extensions(image, aligned_plan, evidence_first=True, context=True)
    protected = frozenset(
        old.id
        for old, new in zip(plan.roads, reviewed.roads, strict=True)
        if old.polygon != new.polygon
    )
    result, proposed = propose_margins(
        image, reviewed, pending=len(plan.unresolved), protected=protected, review_only=True
    )
    return result, aligned, held, proposed


def chunks(data, n):
    for index in range(0, len(data), n):
        yield data[index : index + n]


def valid_issues(issues, size):
    for issue in issues:
        if issue.box:
            validate_box(issue.box, size)


def policy(name):
    if name == "concise":
        return (ROOT / "policy" / "concise.txt").read_text().strip()
    parts = ("streets", name)
    if name in ("compact", "plan", "grouped"):
        parts += ("access", "sketch" if name == "grouped" else "geometry")
    return "\n\n".join((ROOT / "policy" / (n + ".txt")).read_text().strip() for n in parts)


def source_breakpoint():
    return {
        "type": "input_text",
        "text": "End of shared source windows.",
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }


def detail_limit(tile_count):
    """Bound extra views by sheet size. A clear sheet may finish on the first turn."""
    if not 1 <= tile_count <= 12:
        raise ValueError("Compact route window budget")
    return 1 if tile_count <= 4 else 2 if tile_count <= 8 else 5


class VisionAgent:
    def __init__(self, source, gateway, log, check, *, strategy="standard"):
        if strategy not in STRATEGIES:
            raise ValueError("Unknown inspection strategy")
        self.strategy = strategy
        self.source = source
        self.gateway = gateway
        self.log = log
        self.check = check
        self.tiles = tiles(*source.size)
        self.index = overview(source, "source overview")
        self.notes = []
        self.requested = set()
        self.detail_rounds = 0

    def call(self, step, role, content, names, max_tokens, validate):
        # Declare the same pair of schemas for planning and its follow-up.
        # The narrower allowlist still controls which tool the model may invoke.
        declared = names
        allowed = None
        if role == "grouped":
            declared = ["record_source_batch", "view_source_details", "submit_roads"]
            allowed = names
        elif role in ("plan", "compact", "concise") and "view_source_details" not in names:
            declared = [*names, "view_source_details"]
            allowed = names
        toolbox = REVIEW_TOOLS if role in REVIEW_TOOLS else TOOLBOX
        if role == "grouped":
            toolbox = {
                **TOOLBOX,
                "submit_roads": (Sketch, SKETCH_DESCRIPTION),
            }
        tools = [function_tool(name, *toolbox[name]) for name in declared]
        # One bounded correction is allowed for a rejected argument set. Its invalid
        # predecessor stays in the ledger and is not silently scored as a success.
        for attempt in range(2):
            self.check()
            step_key = f"{step}.{attempt}"
            raw = self.gateway.call(
                step_key, policy(role), content, tools, max_tokens, allowed=allowed
            )
            name = raw["name"]
            self.log("proposal", {"step": step_key, "tool": name if name in names else "forbidden"})
            try:
                if name not in names:
                    raise ValueError("Unexpected tool for current stage")
                value = toolbox[name][0].model_validate(raw["arguments"])
                if isinstance(value, Sketch):
                    proposal = value.to_plan()
                    removed = sum(
                        len(before.polygon) - len(after.polygon)
                        for before, after in zip(
                            [*value.roads, *value.exclusions],
                            [*proposal.roads, *proposal.exclusions],
                            strict=True,
                        )
                    )
                    if removed:
                        self.log("zero_edges_removed", {"step": step_key, "count": removed})
                    value = proposal
                validate(value)
            except (ValueError, TypeError) as error:
                if isinstance(error, ValidationError):
                    msg = "; ".join(
                        str(e["loc"]) + ": " + e["type"]
                        for e in error.errors(include_input=False)[:6]
                    )
                else:
                    msg = str(error)[:400]
                self.log("tool_rejected", {"step": step_key, "category": type(error).__name__})
                if attempt:
                    raise ProviderFailure("Two invalid model submissions at " + step) from None
                content = [
                    *content,
                    text(
                        {
                            "validation_error": msg,
                            "previous_attempt": raw["arguments"],
                            "instruction": "Correct the error and resubmit the entire requested object.",
                        }
                    ),
                ]
                continue
            self.log(
                "tool_valid",
                {"step": step_key, "tool": name, "input_sha256": fingerprint(raw["arguments"])},
            )
            return value
        raise RuntimeError("Bounded repair exhausted")

    def read(self):
        for i, group in enumerate(chunks(self.tiles, 4)):
            self.log("stage", {"batch": i + 1, "total": (len(self.tiles) + 3) // 4}, "observe")
            ids = [t["id"] for t in group]
            known = sorted({rid for n in self.notes for rid in n.roads})
            content = [
                text(
                    {
                        "task": "Observe each of these tiles",
                        "required_ids": ids,
                        "known_road_ids": known,
                    }
                ),
                *self.index,
            ]
            for t in group:
                content.extend(pixels(self.source.crop(t["box"]), t))
            batch = self.call(
                f"read.{i}",
                "read",
                content,
                ["record_source_batch"],
                8192,
                lambda v, ids=ids: exact_ids((o.tile_id for o in v.observations), ids),
            )
            self.notes.extend(batch.observations)
            self.log(
                "observed",
                {
                    "ids": ids,
                    "recorded": len(self.notes),
                    "total": len(self.tiles),
                    "image_batch_sha256": fingerprint(content),
                },
            )
        exact_ids((n.tile_id for n in self.notes), (t["id"] for t in self.tiles))

    def traced_inventory(self, plan):
        checked, tips = verify_terminals(self.source, plan, self.check)
        revised, count = trace_banks(self.source, checked, self.notes, self.check)
        try:
            inventory = check_plan(revised, self.notes, self.source.size)
        except ValueError:
            if not tips and not count:
                raise
            # Preserve the validated draft if a proposed change fails a final guard.
            self.log("print_verified", {"skipped": tips + count})
            return check_plan(plan, self.notes, self.source.size)
        if count:
            self.log("bank_retraces", {"count": count})
        paired = sum(
            item.id.startswith("paired-stroke-")
            for item in revised.unresolved[len(checked.unresolved) :]
        )
        staggered = sum(
            item.id.startswith("staggered-") for item in checked.unresolved[len(plan.unresolved) :]
        )
        self.log(
            "print_verified",
            {
                "stopped_at_ink": tips - staggered,
                "staggered_caps": staggered,
                "paired_strokes": paired,
            },
        )
        return inventory

    def plan(self, revision, prior=None, qa=None):
        self.log("stage", {"candidate": revision}, "plan")
        question = {
            "task": "Submit "
            + ("a full corrected" if prior else "an initial")
            + " road inventory.",
            "native_wh": list(self.source.size),
            "source_windows": self.tiles,
            "observations": [n.model_dump() for n in self.notes],
        }
        if prior:
            question.update(prior={k: v for k, v in prior.items() if k != "tiles"}, review=qa)
        content = [text(question), *self.index]
        # Small windows retain their full pixels. On large sheets, send the evidence
        # ledger and foreground context and let the planner ask for native boxes.
        if len(self.tiles) <= 4:
            for t in self.tiles:
                content.extend(pixels(self.source.crop(t["box"]), t))
        else:
            for t in self.tiles:
                thumb = self.source.crop(t["box"])
                thumb.thumbnail((1152, 1152))
                content.extend(pixels(thumb, t | {"display_wh": list(thumb.size)}))

        content.append(
            {
                "type": "input_text",
                "text": "End of shared planning evidence.",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        )

        def valid(v):
            if isinstance(v, Details):
                boxes = set()
                for reg in v.regions:
                    validate_box(reg.box, self.source.size, crop=True)
                    key = tuple(reg.box)
                    if key in self.requested or key in boxes:
                        raise ValueError("Duplicate detail request")
                    boxes.add(key)
            else:
                check_plan(v, self.notes, self.source.size)

        for j in range(3):
            names = ["submit_roads"]
            if j < 2 and self.detail_rounds < 3:
                names.append("view_source_details")
            value = self.call(f"plan.{revision}.{j}", "plan", content, names, 24576, valid)
            if isinstance(value, Plan):
                value, held = review_extensions(
                    self.source, value, evidence_first=True, context=True
                )
                if held:
                    self.log("extensions_held", {"count": held})
                inv = self.traced_inventory(value)
                self.log(
                    "inventory",
                    {
                        "candidate": revision,
                        "roads": len(inv["roads"]),
                        "unresolved": len(inv["unresolved"]),
                        "sha256": fingerprint(inv),
                    },
                )
                return inv
            self.detail_rounds += 1
            for region in value.regions:
                self.requested.add(tuple(region.box))
                content.extend(pixels(self.source.crop(region.box), region.model_dump()))
            self.log("details", {"regions": [r.box for r in value.regions]})
        raise ProviderFailure("No geometry within detail budget")

    def review(self, revision, inv, mask):
        self.log("stage", {"candidate": revision}, "visual_review")
        tinted = overlay(self.source, mask)
        reviewed = []
        for i, group in enumerate(chunks(self.tiles, 2)):
            ids = [t["id"] for t in group]
            content = [
                text(
                    {
                        "task": "Check each original and overlay pair.",
                        "required_ids": ids,
                        "native_wh": list(self.source.size),
                    }
                )
            ]
            for t in group:
                for img, view in [(self.source, "original"), (tinted, "overlay")]:
                    content.extend(pixels(img.crop(t["box"]), t | {"view": view}))

            def valid(v, ids=ids):
                exact_ids((x.tile_id for x in v.reviews), ids)
                valid_issues([issue for x in v.reviews for issue in x.issues], self.source.size)

            batch = self.call(
                f"qa.{revision}.{i}", "review", content, ["record_review_batch"], 4096, valid
            )
            reviewed.extend(batch.reviews)
            self.log("reviewed", {"candidate": revision, "ids": ids, "total": len(self.tiles)})
        exact_ids((n.tile_id for n in reviewed), (t["id"] for t in self.tiles))
        exits = [(r["id"], e["id"]) for r in inv["roads"] for e in r["exits"]]
        content = [
            text(
                {
                    "task": "Render the global verdict",
                    "reviews": [r.model_dump() for r in reviewed],
                    "exits": [
                        {
                            "road_id": r["id"],
                            "exit_id": e["id"],
                            "evidence": e["evidence"],
                            "side": e["side"],
                            "endpoints": e["endpoints"],
                        }
                        for r in inv["roads"]
                        for e in r["exits"]
                    ],
                }
            ),
            *self.index,
            *overview(tinted, "current overlay"),
        ]

        def valid_verdict(v):
            exact_ids(((i.road_id, i.exit_id) for i in v.exits), exits)
            valid_issues(v.issues, self.source.size)

        result = self.call(
            f"verdict.{revision}", "review", content, ["review_sheet"], 8192, valid_verdict
        )
        qa = {
            "candidate": revision,
            "mask_pixels_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "tiles": [r.model_dump() for r in reviewed],
            "verdict": result.model_dump(),
        }
        self.log(
            "verdict",
            {
                "candidate": revision,
                "action": result.action,
                "tile_count": len(reviewed),
                "exits": len(exits),
                "sha256": fingerprint(qa),
            },
        )
        return qa

    def grouped_source(self, rounds):
        """Store evidence while each batch is visible. Keep a full logical input for safe fallback."""
        groups = list(chunks(self.tiles, 4))
        content = list(self.index)
        receipt = {}
        for i, group in enumerate(groups):
            ids = [t["id"] for t in group]
            self.log("stage", {"batch": i + 1, "total": len(groups), "route": "compact"}, "observe")
            message = dict(
                receipt,
                phase="read",
                batch=i + 1,
                total=len(groups),
                required_ids=ids,
                native_wh=list(self.source.size),
            )
            content.append(text(message))
            for tile in group:
                content.extend(pixels(self.source.crop(tile["box"]), tile))
            if not i:
                content.append(source_breakpoint())
            batch = self.call(
                f"sheet.{i}",
                "grouped",
                content,
                ["record_source_batch"],
                8192,
                lambda v, group=group: check_batch(v, group),
            )
            self.notes.extend(batch.observations)
            # If the socket disappears, the independent request still contains the same evidence.
            receipt = {
                "batch_receipt": i + 1,
                "saved_observations": batch.model_dump()["observations"],
            }
            self.log(
                "observed",
                {
                    "ids": ids,
                    "recorded": len(self.notes),
                    "total": len(self.tiles),
                    "image_batch_sha256": fingerprint(content),
                },
            )
        exact_ids((n.tile_id for n in self.notes), (t["id"] for t in self.tiles))
        content.append(
            text(
                dict(
                    receipt,
                    phase="plan",
                    detail_rounds_remaining=rounds,
                    known_road_ids=sorted({r for note in self.notes for r in note.roads}),
                    task="Trace all printed banks exactly. Look beyond missing ink and connect established approaches at measured widths. Preserve an obscured side, bend between facing streets, extend confirmed exits to the sheet, and keep real stubs. Mark inferred spans separately. Check the union for gaps or spill. Resolve each observed ID.",
                )
            )
        )
        self.log("stage", {"candidate": 1, "route": "compact"}, "plan")
        return content, len(groups)

    def compact(self):
        """One context. Large sheets commit tile evidence before geometry."""
        rounds = detail_limit(len(self.tiles))
        ids = [t["id"] for t in self.tiles]
        grouped = len(ids) > 8 and self.strategy == "standard"
        if self.strategy != "standard":
            rounds = 1
        if grouped:
            role, finish = "grouped", "submit_roads"
            content, offset = self.grouped_source(rounds)
        else:
            role = "concise" if self.strategy in ("concise", "preview") else "compact"
            finish, offset = "record_sheet", 0
            self.log("stage", {"batch": 1, "total": 1, "route": "compact"}, "observe")
            content = [
                *self.index,
                text(
                    {
                        "required_ids": ids,
                        "native_wh": list(self.source.size),
                        "detail_rounds_remaining": rounds,
                    }
                ),
            ]
            for tile in self.tiles:
                crop = self.source.crop(tile["box"])
                caption = tile
                if self.strategy == "preview":
                    # Retain the native frame and the same detail tool. Only the first view shrinks.
                    crop.thumbnail((832, 832), Image.Resampling.LANCZOS)
                    caption = {**tile, "display_wh": list(crop.size)}
                content.extend(pixels(crop, caption))
            content.append(source_breakpoint())
            image_hash = fingerprint(content)

        def validate(value):
            if isinstance(value, Details):
                for region in value.regions:
                    detail_size(region.box, self.source.size)
                boxes = [tuple(x.box) for x in value.regions]
                if len(set(boxes)) != len(boxes) or self.requested.intersection(boxes):
                    raise ValueError("Duplicate detail request. Use the views already provided.")
            elif grouped:
                check_plan(value, self.notes, self.source.size)
            else:
                check_plan(value.plan, value.observations, self.source.size)

        for i in range(rounds + 1):
            names = [finish, "view_source_details"] if i < rounds else [finish]
            value = self.call(
                f"sheet.{offset + i}", role, content, names, 18432 if grouped else 14336, validate
            )
            if isinstance(value, Details):
                remaining = rounds - i - 1
                displays = [detail_size(r.box, self.source.size) for r in value.regions]
                self.log(
                    "details",
                    {
                        "round": i + 1,
                        "remaining": remaining,
                        "regions": [r.box for r in value.regions],
                        "display_wh": [list(wh) for wh in displays],
                    },
                )
                for j, (region, display) in enumerate(zip(value.regions, displays, strict=True)):
                    self.requested.add(tuple(region.box))
                    crop = self.source.crop(region.box)
                    caption = dict(
                        region.model_dump(),
                        native_crop_wh=list(crop.size),
                        detail_rounds_remaining=remaining,
                    )
                    if grouped and j == len(displays) - 1:
                        # Keep the checklist next to the last detail, including on a socket
                        # continuation. No extra image, turn or change to the cache prefix.
                        ids_to_resolve = sorted({rid for note in self.notes for rid in note.roads})
                        if sum(len(rid) + 4 for rid in ids_to_resolve) <= 1800:
                            caption["resolve_each_id"] = ids_to_resolve
                    if crop.size != display:
                        crop = crop.resize(display)
                        caption["display_wh"] = list(display)
                    content.extend(pixels(crop, caption))
                continue
            if grouped:
                plan = value
            else:
                plan = value.plan
                self.notes = value.observations
                self.log(
                    "observed",
                    {
                        "ids": ids,
                        "recorded": len(ids),
                        "total": len(ids),
                        "image_batch_sha256": image_hash,
                    },
                )
                self.log("stage", {"candidate": 1, "route": "compact"}, "plan")
            draft_ids = {rid for note in self.notes for rid in note.roads}
            extra = sum(x.id not in draft_ids for x in plan.dismissed)
            if extra:
                self.log("extra_exclusions_retained", {"count": extra})
            if grouped:
                plan, aligned, held, proposed = refine_draft(self.source, plan, self.notes)
                if aligned:
                    self.log("bank_alignments", {"count": aligned})
                if proposed:
                    self.log("margin_reviews", {"count": proposed})
            else:
                plan, held = review_extensions(self.source, plan, evidence_first=True, context=True)
            if held:
                self.log("extensions_held", {"count": held})
            inv = self.traced_inventory(plan)
            self.log(
                "inventory",
                {
                    "candidate": 1,
                    "roads": len(inv["roads"]),
                    "unresolved": len(inv["unresolved"]),
                    "sha256": fingerprint(inv),
                },
            )
            return inv
        raise ProviderFailure("Compact plan unavailable within detail budget")

    def run(self, mode, route="staged"):
        if route == "compact" and mode != "initial":
            raise ValueError("MAX requires staged review")
        if route not in {"staged", "compact"}:
            raise ValueError("Unsupported inference route")
        initial = None
        if route == "compact":
            initial = self.compact()
        else:
            self.read()
        prior = None
        reviews = []
        for revision in (1, 2, 3):
            inv = (
                initial
                if initial is not None
                else self.plan(revision, prior, reviews[-1] if reviews else None)
            )
            self.log("stage", {"candidate": revision}, "render")
            start = time.monotonic()
            with TRACER.start_as_current_span(
                "execute_tool render", record_exception=False, set_status_on_exception=False
            ):
                trace_stats = {}
                mask, alerts, roads = render(
                    self.source, inv, self.check, trace_banks=True, trace_stats=trace_stats
                )
            self.log("bank_trace", trace_stats)
            spans = [s["via"] for r in inv["roads"] for s in r.get("inferred_edges", ())]
            if spans:
                self.log(
                    "inferred_edges",
                    {kind: spans.count(kind) for kind in ("junction", "width", "frame")},
                )
            self.log(
                "rendered",
                {
                    "candidate": revision,
                    "seconds": round(time.monotonic() - start, 4),
                    "street_pixels": int(mask.astype(bool).sum()),
                },
            )
            if mode == "initial":
                return inv, mask, alerts, roads, None
            qa = self.review(revision, inv, mask)
            reviews.append(qa)
            verdict = qa["verdict"]
            if verdict["action"] == "revise" and revision < 3:
                prior = inv
                continue
            for issue in verdict["issues"] + [j for v in qa["tiles"] for j in v["issues"]]:
                alerts.append(alert("review", issue["evidence"], issue["box"]))
            for e in verdict["exits"]:
                if e["status"] != "labelled":
                    alerts.append(alert("exit", e["evidence"], None, label=e["road_id"]))
            if verdict["action"] != "retain":
                alerts.append(alert("escalation", verdict["observation"]))
            return inv, mask, alerts, roads, {"reviews": reviews, "selected": revision}
        raise RuntimeError("Revision bound reached")
