"""Crash-tolerant task execution. A lease fences every publication and paid request."""

from __future__ import annotations

import json
import logging
import random
import signal
import sqlite3
import threading
import time
from contextlib import contextmanager

import cv2
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from .agent import VisionAgent
from .artifacts import build_revision, load_parent, read_scan
from .config import GEOMETRY_MODES, MATERIAL_GUARDS
from .contracts import load_inventory
from .masks import digest
from .provider import Gateway, ProviderFailure
from .render import render
from .scheduling import Temporary
from .self_review import review_draft
from .store import Conflict, LostLease, Store, local_contention

LOGGER = logging.getLogger("streetops")
TRACER = trace.get_tracer("streetops.worker")


@contextmanager
def lease(store, item):
    job, token = item["id"], item["lease"]
    finished = threading.Event()
    lost = threading.Event()

    def pulse():
        while not finished.wait(max(0.1, store.settings.lease_seconds / 3)):
            try:
                store.heartbeat(job, token)
            except Exception:
                lost.set()
                return

    def check():
        if lost.is_set():
            raise LostLease("Worker heartbeat lost")
        store.check(job, token)

    thread = threading.Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield check
    finally:
        finished.set()
        thread.join(timeout=2)


def execute(store: Store, item, check, gateway_factory):
    job, token = item["id"], item["lease"]

    guard = item["config"].get("guard")
    if item["config"].get("route") in ("source_v2", "source_v21") and (
        item["mode"] != "initial"
        or guard
        or item["config"].get("surface")
        or item["config"].get("memory")
        or item["config"].get("trim_overlap")
    ):
        raise ValueError("Source V2 cannot use legacy postprocessing")
    strict = guard == "reconstruct" or guard in MATERIAL_GUARDS
    compact = item["mode"] == "initial" and item["config"].get("route") == "compact"
    skipped = []
    locked = []
    considered = []
    held = []

    def log(kind, data, stage=None):
        store.trace(job, token, kind, data, stage)
        if strict:
            if kind == "discovery":
                for option in data.get("proposals", []):
                    # Only a dry-run topology rejection has no decision. Keep
                    # its footprint locked, but allow a disjoint part to qualify.
                    retry = (
                        guard == "bank_alignment"
                        and option.get("action") == "remove"
                        and option.get("outcome") == "held"
                        and option.get("reason") in {"break", "pinch", "loop", "exit"}
                        and "verdict" not in option
                    )
                    (held if retry else considered).append(option["polygon"])
                locked.extend(e["polygon"] for e in data["edits"] if e["outcome"] == "applied")
            if kind == "passages":
                locked.extend(e["banks"] for e in data["added"])
            if kind == "frontage":
                # A later ink trim must not remove the shoulders recovered at a pinch.
                locked.extend(e["envelope"] for e in data["changes"] if "envelope" in e)
        if kind == "degraded":
            skipped.append(f"{data['step']} ({data['reason']})")

    log("stage", {}, "validate")
    image = read_scan(store, item)
    if item["mode"] == "replay":
        path = store.cases / job / "replay.json"
        if digest(path) != item["config"]["inventory_sha256"]:
            raise ValueError("Replay file changed")
        inventory = load_inventory(json.loads(path.read_bytes()), image.size)
        log(
            "replayed",
            {"tiles": len(inventory["tiles"]), "roads": len(inventory["roads"])},
            "render",
        )
        start = time.monotonic()
        mask, alerts, roads = render(image, inventory, check)
        log(
            "rendered",
            {
                "seconds": round(time.monotonic() - start, 4),
                "candidate": 1,
                "street_pixels": int(mask.astype(bool).sum()),
            },
        )
        qa = None
    else:
        gateway = gateway_factory(store, item)
        try:
            memory = item["config"].get("memory", "sheet")
            # Keep archived agents on the original four-argument constructor.
            options = {} if memory == "sheet" else {"memory": memory}
            if item["config"].get("street_policy") == "evidence":
                options["street_policy"] = "evidence"
            if item["config"].get("trim_overlap"):
                options["trim_overlap"] = True
            if guard:
                options["guard"] = guard
            agent = VisionAgent(image, gateway, log, check, **options)
            if item["mode"] == "self_review":
                inv, parent = load_parent(store, item)
                log(
                    "parent_verified",
                    {
                        "manifest": item["config"]["parent_manifest"],
                        "mask": item["config"]["parent_mask"],
                    },
                )
                inventory, mask, alerts, roads, qa = review_draft(
                    agent, inv, parent, item["config"]["surface"]
                )
                qa["parent_manifest"] = item["config"]["parent_manifest"]
            else:
                inventory, mask, alerts, roads, qa = agent.run(
                    item["mode"], item["config"].get("route", "staged")
                )
        finally:
            gateway.close()
    check()
    if compact and strict and not skipped:
        from .frontage import verify_frontages
        from .render import alert, padded_box

        start = time.monotonic()
        mask, spans = verify_frontages(image, mask, inventory, locked + considered, check)
        log("wall_spans", dict(edits=spans, seconds=round(time.monotonic() - start, 4)))
        for span in spans:
            if span["outcome"] == "applied":
                locked.append(span["polygon"])
                alerts.append(
                    alert(
                        "boundary",
                        "A strip of building paint was trimmed along continuous printed ink. Check both ends and the street width.",
                        padded_box(span["polygon"], image.size),
                        label=span["label"],
                    )
                )
    if compact and guard in MATERIAL_GUARDS:
        from .material import inspect, review_alert

        start = time.monotonic()
        mask, findings = inspect(
            image,
            mask,
            inventory,
            locked + considered,
            check,
            advisory=bool(skipped),
            align=guard == "bank_alignment",
            held=held,
        )
        log(
            "material_checked",
            dict(findings=findings, seconds=round(time.monotonic() - start, 4)),
        )
        for finding in findings:
            if finding["outcome"] == "applied":
                locked.append(finding["polygon"])
                if finding.get("includes_seed"):
                    locked.append(finding["seed"])
            alerts.append(review_alert(finding, image.size))
    center = surface = None
    if item["config"].get("surface") and item["mode"] == "initial":
        from .surface import inner_surface

        start = time.monotonic()
        proposed, surface = inner_surface(
            image,
            mask,
            inventory,
            check,
            locked=locked,
            strict=strict,
        )
        log(
            "boundary_checked",
            dict(surface, seconds=round(time.monotonic() - start, 4)),
            "boundary",
        )
        if surface["fallback"]:
            alerts.append(
                {
                    "kind": "boundary",
                    "box": None,
                    "description": "Topology guard retained the original printed boundary. Check narrow junctions.",
                }
            )
        elif surface["removed_px"]:
            center, mask = mask, proposed
            alerts.append(
                {
                    "kind": "boundary",
                    "box": None,
                    "description": "Compare the inner bank with the ink center. Confirm that the street width and exits are preserved.",
                }
            )
    if compact and item["config"].get("memory") in GEOMETRY_MODES:
        # Check the actual publication candidate after all local stages. No model
        # call or late automatic edit may override the topology vetoes.
        alerts.extend(agent.geometry.final_check(mask, log))
    if skipped:
        alerts.append(
            {
                "kind": "escalation",
                "description": "Optional checks skipped: "
                + ", ".join(skipped)
                + ". Inspect missing streets, junctions and building edges before approval.",
                "box": None,
            }
        )
    log("stage", {"alert_count": len(alerts)}, "verify")
    build_revision(
        store,
        item,
        image,
        mask,
        inventory,
        alerts,
        roads,
        qa=qa,
        token=token,
        center=center,
        surface=surface,
    )


def run_one(store: Store, only=None, *, gateway_factory=Gateway):
    item = store.claim(only)
    if not item:
        return None
    job, token = item["id"], item["lease"]
    with (
        lease(store, item) as check,
        TRACER.start_as_current_span(
            "invoke_agent streetops", record_exception=False, set_status_on_exception=False
        ) as span,
    ):
        span.set_attribute("streetops.job", job)
        span.set_attribute("streetops.mode", item["mode"])
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.agent.name", "streetops")
        try:
            execute(store, item, check, gateway_factory)
        except LostLease:
            span.set_status(StatusCode.ERROR, "lost lease")
        except Exception as error:
            # Do not expose raw provider responses, prompts, credentials or paths.
            temporary = error if isinstance(error, Temporary) else None
            if temporary:
                reason = "Provider unavailable. Check the request ledger."
            elif isinstance(error, (ProviderFailure, Conflict)):
                reason = str(error)[:280]
            elif isinstance(error, ValueError) and type(error) is ValueError:
                reason = "Validation failed. Inspect source, inventory, or pinned workflow."
            else:
                reason = f"Worker {type(error).__name__} during {store.job(job)['stage']}"
            span.set_status(StatusCode.ERROR, type(error).__name__)
            LOGGER.warning("Job %s stopped (%s)", job, type(error).__name__)
            try:
                store.fail(job, token, reason, temporary=temporary)
            except LostLease:
                pass
    return store.job(job)["state"]


def setup_tracing(settings):
    if not settings.otlp:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "streetops-worker"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider


def worker(store: Store, stop=None):
    cv2.setNumThreads(2)
    if stop is None:
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
    provider = setup_tracing(store.settings)
    try:
        delay = 0.5
        while not stop.is_set():
            try:
                state = run_one(store)
            except sqlite3.OperationalError as exc:
                if not local_contention(exc):
                    raise
                LOGGER.warning("Worker waiting for local database lock")
                stop.wait(random.uniform(delay, delay * 1.5))
                delay = min(5, delay * 2)
                continue
            delay = 0.5
            if state is None:
                stop.wait(random.uniform(0.5, 0.8))
    finally:
        if provider:
            provider.shutdown()
