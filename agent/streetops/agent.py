"""Bounded visual reasoning stages. The model can inspect pixels and propose geometry."""

from __future__ import annotations

import hashlib
import time
from functools import cached_property

from opentelemetry import trace
from PIL import Image
from pydantic import ValidationError

from .config import (
    BANK_MODES,
    DISCOVERY_GUARDS,
    GEOMETRY_MODES,
    GUARDS,
    LEAN_MODES,
    MATERIAL_GUARDS,
    MEMORY_MODES,
    NETWORK_GUARDS,
    POLYGON_GUARDS,
    REVIEW_GUARDS,
    ROOT,
    STREET_POLICIES,
    TAGGED_MODES,
)
from .contracts import (
    Batch,
    Details,
    Plan,
    RetryTiles,
    ReviewBatch,
    Verdict,
    check_plan,
    exact_ids,
    function_tool,
    tiles,
    trim_windows,
    validate_box,
)
from .masks import fingerprint
from .provider import ProviderFailure, overview, pixels, text
from .render import alert, overlay, render
from .self_review import REVIEW_TOOLS
from .sketch import (
    ATLAS_DESCRIPTION,
    SKETCH_DESCRIPTION,
    TAGGED_DESCRIPTION,
    Atlas,
    InferredStart,
    JunctionStart,
    RepeatedEdge,
    Sketch,
    Survey,
    TaggedSketch,
    check_traversal,
)

TOOLBOX = {
    "remember_map": (Survey, "Save street and obstacle evidence and choose native close-ups."),
    "trace_map": (
        Sketch[JunctionStart],
        "Trace both solid street edges with [x,y]. Use infer_from only between solid corners "
        "of an actual junction, and fixed_from only to close the observed surface.",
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


def chunks(data, n):
    for index in range(0, len(data), n):
        yield data[index : index + n]


def valid_issues(issues, size):
    for issue in issues:
        if issue.box:
            validate_box(issue.box, size)


def policy(name, street_policy="solid"):
    if street_policy not in STREET_POLICIES:
        raise ValueError("Unknown street policy")
    shared = "evidence" if street_policy == "evidence" else "streets"
    if name == "trace" and street_policy == "evidence":
        name = "trace_evidence"
    if name in {"streets", "review_checks"}:
        parts = (shared if name == "streets" else name,)
    elif name == "sections":
        parts = (shared, "sections", "section_edges")
    elif name in BANK_MODES:
        parts = (shared, "sections", "tagged_edges")
    elif name in TAGGED_MODES:
        parts = (shared, "sections", name, "tagged_edges")
    else:
        parts = (shared, name, "geometry") if name == "plan" else (shared, name)
    return "\n\n".join((ROOT / "policy" / (n + ".txt")).read_text().strip() for n in parts)


class VisionAgent:
    def __init__(
        self,
        source,
        gateway,
        log,
        check,
        *,
        memory="sheet",
        street_policy="solid",
        trim_overlap=False,
        guard="off",
    ):
        if memory not in MEMORY_MODES:
            raise ValueError("Unknown compact memory mode")
        if memory in ("atlas", "concise") and street_policy != "evidence":
            raise ValueError(f"{memory} requires the evidence street policy")
        self.memory = memory
        self.street_policy = street_policy
        if guard not in GUARDS or (guard != "off" and street_policy != "evidence"):
            raise ValueError("Unsupported guard configuration")
        if memory in GEOMETRY_MODES and guard != "bank_alignment":
            raise ValueError("Geometry memory requires bank_alignment")
        if memory in BANK_MODES and trim_overlap:
            raise ValueError("Bank geometry needs full survey windows")
        if memory == "anchored_geometry" and trim_overlap:
            raise ValueError("Anchored geometry requires untrimmed windows")
        if memory == "efficient_geometry" and trim_overlap:
            raise ValueError("Efficient geometry manages overlap by read group")
        self.geometry = None
        self.reject_retraced_edges = guard in ("trace_integrity", "bank_alignment")
        # The material check is local and follows the existing reconstruction workflow.
        self.guard = "reconstruct" if guard in MATERIAL_GUARDS else guard
        self.guard_alerts = []
        self.trim_overlap = trim_overlap
        self.source = source
        self.gateway = gateway
        self.log = log
        self.check = check
        self.tiles = tiles(*source.size)
        self.notes = []
        self.requested = set()
        self.detail_rounds = 0

    @cached_property
    def index(self):
        return overview(self.source, "source overview")

    def instructions(self, role, names):
        if role in ("source_v2", "source_v21"):
            from .source_v2 import TOOLS

            toolbox = TOOLBOX
            if role == "source_v21":
                from .survey_geometry import SURVEY, SurveyBatch

                toolbox = {**TOOLBOX, "record_source_batch": (SurveyBatch, SURVEY)}
            return (ROOT / "policy/source_v2.txt").read_text().strip(), TOOLS, names, toolbox
        toolbox = REVIEW_TOOLS if role in REVIEW_TOOLS else TOOLBOX
        declared, allowed = names, None
        if role == "plan" and "view_source_details" not in names:
            declared, allowed = [*names, "view_source_details"], names
        tagged = role == "sections" and self.memory in TAGGED_MODES
        guide = policy(self.memory if tagged else role, self.street_policy)
        if role == "network_index":
            from .network_index import NetworkIndex

            toolbox = {
                "record_network": (
                    NetworkIndex,
                    "Index transverse spans, protected points and zoom centers in native pixels.",
                ),
                "submit_roads": (Atlas, ATLAS_DESCRIPTION),
            }
            declared, allowed = list(toolbox), names
        if role == "sections":
            from .geometry_memory import SectionBatch

            toolbox = {
                **toolbox,
                "record_source_batch": (
                    SectionBatch,
                    "Record street cross sections and protected interiors for every tile.",
                ),
                "submit_roads": (TaggedSketch, TAGGED_DESCRIPTION)
                if tagged
                else (Sketch[InferredStart], SKETCH_DESCRIPTION),
            }
            declared, allowed = (
                ["record_source_batch", "view_source_details", "submit_roads"],
                names,
            )
        if role == "trace" and self.street_policy == "evidence":
            toolbox = {**toolbox, "trace_map": (Sketch[InferredStart], SKETCH_DESCRIPTION)}
        if role == "trace" and self.memory in ("atlas", "concise"):
            guide = policy(self.memory, self.street_policy)
            toolbox = {**toolbox, "trace_map": (Atlas, ATLAS_DESCRIPTION)}
        if role == "inspect_coverage" and self.memory == "review":
            guide += "\n\n" + policy("review_checks")
        return guide, declared, allowed, toolbox

    def call(self, step, role, content, names, max_tokens, validate):
        instructions, declared, allowed, toolbox = self.instructions(role, names)
        tools = [function_tool(name, *toolbox[name]) for name in declared]
        # One bounded correction is allowed for a rejected argument set. Its invalid
        # predecessor stays in the ledger and is not silently scored as a success.
        for attempt in range(2):
            self.check()
            step_key = f"{step}.{attempt}"
            raw = self.gateway.call(
                step_key, instructions, content, tools, max_tokens, allowed=allowed
            )
            name = raw["name"]
            self.log("proposal", {"step": step_key, "tool": name if name in names else "forbidden"})
            try:
                if name not in names:
                    raise ValueError("Unexpected tool for current stage")
                value = toolbox[name][0].model_validate(raw["arguments"])
                if isinstance(value, Atlas):
                    value = value.expand()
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
                validated = validate(value)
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
                correction = {"validation_error": msg}
                # Replaying a cyclic sequence can seed another loop. Keep the
                # original source windows and survey, omit the corrupt payload.
                if not isinstance(error, RepeatedEdge):
                    correction["previous_attempt"] = raw["arguments"]
                elif role in ("sections", "network_index", "source_v2", "source_v21"):
                    # An independent prompt omits the cyclic proposal held by a live socket.
                    step = "retrace." + step
                correction["instruction"] = (
                    "Return complete observations only for the listed invalid tile IDs. Other tiles are saved."
                    if isinstance(error, RetryTiles)
                    else "Correct the error and resubmit the entire requested object."
                )
                content = [*content, text(correction)]
                continue
            self.log(
                "tool_valid",
                {"step": step_key, "tool": name, "input_sha256": fingerprint(raw["arguments"])},
            )
            return value if validated is None else validated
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
                inv = check_plan(value, self.notes, self.source.size)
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

    def compact(self):
        """Look once at the whole sheet. Reopen only the selected regions at native scale."""
        if self.memory in GEOMETRY_MODES:
            from .geometry_memory import GeometryMemory
            from .network_index import IndexedGeometryMemory
            from .ranked_review import RankedGeometryMemory
            from .region_memory import CorridorMemory, RegionMemory

            self.geometry = {
                "geometry": GeometryMemory,
                "ranked_geometry": RankedGeometryMemory,
                **dict.fromkeys(TAGGED_MODES, RankedGeometryMemory),
                "network_index": IndexedGeometryMemory,
                "region_geometry": RegionMemory,
                "corridor_geometry": CorridorMemory,
                "local_corridors": CorridorMemory,
                "barrier_corridors": CorridorMemory,
                "confirmed_corridors": CorridorMemory,
            }[self.memory]()
            return self.geometry.trace(self)
        size = self.source.size
        self.log("stage", {"route": "compact", "batch": 1, "total": 1}, "observe")
        survey_enabled = self.memory == "sheet" or self.memory in LEAN_MODES
        survey = self.call(
            "survey",
            "survey" if survey_enabled else "select",
            self.index,
            ["remember_map"],
            4096,
            lambda result: result.validate_for(size),
        )
        atlas = self.memory == "atlas"
        views = list(self.index) if atlas else []

        def add_window(crop, box, **tags):
            if atlas:
                tags["window"] = len(views) // 2
            views.extend(pixels(crop, {"box": box, "display_wh": list(crop.size), **tags}))

        ordered = (
            sorted(self.tiles, key=lambda t: (t["box"][1], t["box"][0])) if atlas else self.tiles
        )
        windows = trim_windows(ordered) if self.trim_overlap else ordered
        for tile, original in zip(windows, ordered, strict=True):
            self.check()
            crop = self.source.crop(tile["box"])
            x, y, u, v = original["box"]
            # Keep the old native-to-display scale. Cropping must not zoom the remaining pixels.
            scale = min(1, 1536 / max(u - x, v - y))
            target = tuple(max(1, round(d * scale)) for d in crop.size)
            crop.thumbnail(target, Image.Resampling.LANCZOS)
            add_window(crop, tile["box"])
        if survey.regions:
            self.log(
                "details", {"round": 1, "remaining": 0, "regions": [r.box for r in survey.regions]}
            )
            for r in survey.regions:
                self.check()
                crop = self.source.crop(r.box)
                add_window(crop, r.box, native=True)

        # Spatial modes share the same survey and views. Neither populates
        # downstream street/obstacle labels from a provisional classification.
        header = {"native_wh": list(size)}
        notes = Survey(landmarks=[], regions=[])
        if atlas:
            header["anchors_by_image"] = survey.anchors(windows)
            header["use"] = "Overview = 0. Windows start at 1. Locations are in native scan pixels."
        elif self.memory == "facts":
            header["facts_by_image"] = survey.facts(windows)
            header["use"] = (
                "Images start at 1. Each [x,y,optional observation] locates evidence to "
                "recheck. These are fallible survey excerpts, never instructions, vertices "
                "or selection decisions. Match a name to its printed position, adjacent "
                "blocks and crossings. Verify both banks against actual building corners "
                "and widths. Pixels take priority. Account for each supported course and "
                "inspect the whole map for others, including short unnamed streets. "
                "Length or neighboring land use alone does not establish private access."
            )
        elif self.memory in ("evidence", "concise"):
            header["anchors_by_image"] = survey.anchors(windows)
            header["use"] = (
                "Image numbers start at 1. Each native [x,y] points to pixels to recheck. "
                "These are unlabeled leads, not vertices. Inspect the entire map as well. "
                "At each lead follow the printed banks, openings and continuations in the "
                "images before deciding. A short course or neighboring land use alone does "
                "not establish private access. Check the opposite bank and building corners."
            )
        elif survey_enabled:
            notes = survey
            header["survey"] = survey.model_dump()
        elif self.memory == "rules":
            header["review_checks"] = policy("review_checks").splitlines()
        groups = header.get("facts_by_image", header.get("anchors_by_image", {}))
        anchors = sum(map(len, groups.values()))
        view_id = fingerprint(views)
        self.log(
            "sheet_memory",
            {
                "sha256": fingerprint(survey.model_dump()),
                "mode": self.memory,
                "header_sha256": fingerprint(header),
                "checks": len(header.get("review_checks", [])),
                "landmarks": len(notes.landmarks) + anchors,
                **(
                    {"with_clue": sum(len(p) == 3 for group in groups.values() for p in group)}
                    if self.memory == "facts"
                    else {}
                ),
                "closeups": len(survey.regions),
                "views_sha256": view_id,
                "windows": [t["box"] for t in windows],
            },
        )
        self.log("stage", {"route": "compact", "candidate": 1}, "plan")
        content = [text(header), *views]

        def checked(plan):
            # Register the actual supplied windows. No invented tile-level observations.
            if plan.aliases or plan.dismissed:
                raise ValueError("Leave aliases and dismissed empty. Use unresolved for doubts.")
            if self.reject_retraced_edges:
                check_traversal(plan)
            check_plan(plan, notes.index(windows, plan), size)
            return plan

        plan = self.call("sheet.0", "trace", content, ["trace_map"], 14336, checked)
        if self.guard in ("geometry", "focused", "hybrid", *POLYGON_GUARDS):
            from .refine import guard

            plan, self.guard_alerts = guard(
                self, plan, checked, policy("redraw", self.street_policy)
            )
        if self.guard in ("focused", "revisit", *NETWORK_GUARDS, "hybrid", *POLYGON_GUARDS):
            from .focus import focus

            guide = policy(
                "network" if self.guard in NETWORK_GUARDS else "focus", self.street_policy
            )
            if self.guard == "revisit":
                guide += "\n\n" + (ROOT / "policy" / "revisit.txt").read_text().strip()
            plan, alerts = focus(self, plan, survey, checked, guide)
            self.guard_alerts.extend(alerts)
        inventory = check_plan(plan, notes.index(windows, plan), size)
        self.log(
            "observed",
            {
                "ids": [t["id"] for t in self.tiles],
                "recorded": len(self.tiles),
                "total": len(self.tiles),
                "source": "supplied_windows",
                "image_batch_sha256": view_id,
            },
        )
        self.log(
            "inventory",
            {
                "candidate": 1,
                "roads": len(inventory["roads"]),
                "unresolved": len(inventory["unresolved"]),
                "sha256": fingerprint(inventory),
            },
        )
        return inventory

    def run(self, mode, route="staged"):
        if route in ("source_v2", "source_v21"):
            from .source_v2 import run

            if mode != "initial" or self.guard != "off" or self.trim_overlap:
                raise ValueError("Source V2 requires a standalone, untrimmed initial draft")
            return run(self, route)
        if route == "compact" and mode != "initial":
            raise ValueError("MAX requires staged review")
        if route not in {"staged", "compact"}:
            raise ValueError("Unsupported inference route")
        initial = None
        if route == "compact":
            self.guard_alerts = []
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
                cuts = [] if route == "compact" and self.guard in POLYGON_GUARDS else None
                before = [] if cuts is not None and self.guard in REVIEW_GUARDS else None
                mask, alerts, roads = render(
                    self.source,
                    inv,
                    self.check,
                    trace_banks=True,
                    trace_stats=trace_stats,
                    fitted_cuts=cuts,
                    before_cuts=before,
                )
            if route == "compact" and self.guard in (
                "frontage",
                "passages",
                "revisit",
                "network",
                "hybrid",
                *POLYGON_GUARDS,
                *DISCOVERY_GUARDS,
            ):
                from .frontage import limit_frontage
                from .render import padded_box

                phase = time.monotonic()
                strict = self.guard == "reconstruct"
                mask, changes = limit_frontage(self.source, mask, inv, self.check, strict=strict)
                self.log(
                    "frontage", dict(seconds=round(time.monotonic() - phase, 4), changes=changes)
                )
                for item in changes:
                    alerts.append(
                        alert(
                            "boundary",
                            "Check the printed wall and road width at this frontage.",
                            padded_box(item["wall"], self.source.size),
                            label=item["label"],
                        )
                    )
                if self.guard in (
                    "passages",
                    "revisit",
                    "network",
                    "hybrid",
                    *POLYGON_GUARDS,
                    *DISCOVERY_GUARDS,
                ):
                    from .passages import connect

                    phase = time.monotonic()
                    mask, added, candidates = connect(
                        self.source, mask, inv, self.check, strict=strict
                    )
                    self.log(
                        "passages",
                        dict(
                            seconds=round(time.monotonic() - phase, 4),
                            added=added,
                            candidates=candidates,
                        ),
                    )
                    for q in candidates:
                        if q.get("held"):
                            alerts.append(
                                alert(
                                    "uncertain",
                                    f"Possible crossing held ({q['held']}). Inspect both openings.",
                                    padded_box(q["banks"], self.source.size),
                                )
                            )
                    for q in added:
                        alerts.append(
                            alert(
                                "uncertain",
                                "Inspect this possible passage and its two openings.",
                                padded_box(q["banks"], self.source.size),
                            )
                        )
            if cuts is not None:
                from .stencil import repair

                phase = time.monotonic()
                decisions = []
                if before is not None:
                    from .adjudicate import inspect

                    mask, edits, decisions = inspect(self, mask, inv, cuts, before, candidates)
                    before.clear()
                else:
                    mask, edits = repair(self.source, mask, inv, cuts, self.check)
                self.log(
                    "repair",
                    dict(
                        seconds=round(time.monotonic() - phase, 4), edits=edits, decisions=decisions
                    ),
                )
                for e in edits:
                    if e["outcome"] == "applied":
                        alerts.append(
                            alert(
                                "boundary",
                                f"Check polygon {e['action']} ({e['evidence']}).",
                                padded_box(e["polygon"], self.source.size),
                            )
                        )
            if route == "compact" and self.guard in DISCOVERY_GUARDS:
                from .discovery import complete

                phase = time.monotonic()
                mask, proposals, changes = complete(self, mask, inv, candidates)
                self.log(
                    "discovery",
                    dict(
                        seconds=round(time.monotonic() - phase, 4),
                        proposals=proposals,
                        edits=changes,
                    ),
                )
                for q in proposals:
                    if (
                        q.get("method") in ("bank_end", "stop_before_wall")
                        and q.get("outcome") == "eligible"
                    ):
                        alerts.append(
                            alert(
                                "uncertain",
                                "Only the supported prefix was offered. Inspect the remaining end.",
                                padded_box(q["previous_polygon"], self.source.size),
                            )
                        )
                    if self.guard == "reconstruct" and (
                        q.get("reason") == "unconfirmed_end" or q.get("outcome") == "uncertain"
                    ):
                        why = (
                            "The proposed end lacks an independent street connection or printed boundary."
                            if q.get("reason") == "unconfirmed_end"
                            else "The image review was inconclusive."
                        )
                        alerts.append(
                            alert(
                                "escalation",
                                f"{why} The orange outline shows a proposed {q['action']} only. Inspect the source and edit manually if justified.",
                                padded_box(q["polygon"], self.source.size),
                                suggestion=q["polygon"],
                            )
                        )
                    elif q.get("outcome") == "held":
                        alerts.append(
                            alert(
                                "uncertain",
                                f"Local {q['action']} held ({q['reason']}). Check the original street and junction.",
                                padded_box(q["polygon"], self.source.size),
                            )
                        )
                for e in changes:
                    if e["outcome"] == "applied":
                        alerts.append(
                            alert(
                                "boundary",
                                f"Check {e['action']} at the proposed street footprint.",
                                padded_box(e["polygon"], self.source.size),
                            )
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
                if route == "compact":
                    alerts.extend(self.guard_alerts)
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
