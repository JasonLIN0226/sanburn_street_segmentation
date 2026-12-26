"""Commands deliberately separate offline preparation, execution, grading and approval."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from . import artifacts
from .config import (
    EFFORT,
    EFFORTS,
    MODEL,
    MODEL_MULTIPLIERS,
    STRATEGIES,
    USD,
    Settings,
    default_data,
    dollars,
    workflow_version,
)
from .evaluation import DEFAULT_REVIEW_PX, REVIEW_RADII, SOURCES, evaluate_manifest, evaluate_pair
from .masks import digest, json_bytes
from .metrics import public_job, summary
from .store import Conflict, Store

WEB_PORT = 18977


def parser():
    p = argparse.ArgumentParser(prog="streetops", description=__doc__)
    p.add_argument("--data", type=Path, help="Use this local workspace and budget ledger")
    cmds = p.add_subparsers(required=True, dest="cmd")
    web = cmds.add_parser("serve", help="Serve the local review console")
    web.add_argument(
        "--port",
        type=int,
        default=os.getenv("STREETOPS_PORT", str(WEB_PORT)),
        help=f"Web UI port (default {WEB_PORT}, or STREETOPS_PORT)",
    )
    web.add_argument("--no-worker", action="store_true")
    web.add_argument(
        "--demo", action="store_true", help="Queue a free example only on an empty workspace"
    )
    cmds.add_parser("worker", help="Run a dedicated worker")
    demo = cmds.add_parser("demo", help="Render Camden from archived geometry, offline")
    demo.add_argument("--idempotency-key")
    tx = cmds.add_parser("submit", help="Queue a source scan with an explicit idempotency key")
    for command in (web, tx):
        command.add_argument(
            "--transport",
            choices=("websocket", "http"),
            default=os.getenv("STREETOPS_TRANSPORT", "websocket"),
            help="Compact Initial transport (default websocket, or STREETOPS_TRANSPORT)",
        )
    tx.add_argument("scan", type=Path)
    tx.add_argument("--name", required=True)
    tx.add_argument("--idempotency-key", required=True)
    tx.add_argument("--replay", type=Path, help="Source-bound plan for free playback")
    tx.add_argument("--mode", choices=("initial", "max", "replay"), default="replay")
    tx.add_argument("--confirm-paid", action="store_true")
    tx.add_argument("--cap-usd", type=dollars)
    sr = cmds.add_parser(
        "self-review", help="Review an unedited Initial job and create a separate candidate"
    )
    sr.add_argument("parent", help="Initial job ID")
    sr.add_argument("--confirm-paid", action="store_true")
    sr.add_argument("--idempotency-key", required=True)
    sr.add_argument("--cap-usd", type=dollars, required=True)
    tx.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="standard",
        help="Initial only. joint, concise and preview opt in to a single batch with one optional detail round.",
    )
    for cmd in (tx, sr):
        cmd.add_argument("--model", choices=tuple(MODEL_MULTIPLIERS), default=MODEL)
        cmd.add_argument("--effort", choices=EFFORTS, default=EFFORT)
    cmds.add_parser("stats", help="Show per-mode outcomes and cost ledger")
    for cmd in ("inspect", "process", "cancel", "retry", "export"):
        sub = cmds.add_parser(cmd)
        sub.add_argument("job")
        if cmd == "export":
            sub.add_argument("destination", type=Path)
        elif cmd == "retry":
            sub.add_argument("--confirm-paid", action="store_true")
    recon = cmds.add_parser("reconcile", help="Record a previously verified ambiguous charge")
    recon.add_argument("request_id")
    recon.add_argument("--charged-usd", required=True)
    recon.add_argument("--receipt", required=True, help="Non-sensitive evidence ID only")
    grade = cmds.add_parser("evaluate", help="Grade a frozen local manifest offline")
    grade.add_argument("manifest", type=Path)
    grade.add_argument("--out", type=Path)
    single = cmds.add_parser(
        "grade", help="Grade the immutable first draft locally without sending labels to the agent"
    )
    for command in (grade, single):
        command.add_argument(
            "--review-px",
            type=int,
            choices=REVIEW_RADII,
            default=DEFAULT_REVIEW_PX,
            help="Native-pixel review radius (default %(default)s); no automatic release decision",
        )
    single.add_argument("job")
    single.add_argument("reference", type=Path, help="Native LabelMe st1 mask, binary PNG, or TIFF")
    single.add_argument(
        "--source", required=True, choices=SOURCES, help="How this reference was produced"
    )
    single.add_argument("--policy", required=True, help="Frozen annotation guideline identifier")
    single.add_argument(
        "--expected-scan-sha256", help="Digest recorded alongside the human reference"
    )
    single.add_argument(
        "--anchors", type=Path, help="Local JSON array of native [[x,y],[x,y]] pairs"
    )
    single.add_argument(
        "--out", type=Path, help="Write a fresh, path-free scorecard outside the workspace"
    )
    seal = cmds.add_parser("bind", help="Bind trusted, matching archived geometry to its source")
    seal.add_argument("scan", type=Path)
    seal.add_argument("inventory", type=Path)
    seal.add_argument(
        "--original-sha256", required=True, help="Source hash recorded by the original run"
    )
    seal.add_argument("--out", type=Path, required=True)
    verify = cmds.add_parser("verify", help="Check a release ZIP without extracting it")
    verify.add_argument("archive", type=Path)
    cmds.add_parser("token-hash", help="Hash a named user's high-entropy access token locally")
    return p


def execute(args):
    if args.cmd == "grade":
        # This is a separate, local-only process. Do not accept live credentials or user registry settings.
        target = (
            args.data or Path(os.environ.get("STREETOPS_DATA") or default_data())
        ).expanduser()
        if not (target / "streetops.sqlite3").is_file():
            raise ValueError("No existing workspace at this location")
        store = Store(Settings(data=target))
        original = store.job(args.job)
        current = store.revision(args.job, 1)
        path = artifacts.verify(store, args.job, current)
        if (
            digest(store.cases / args.job / "input") != original["source"]
            or current["meta"]["source_sha256"] != original["source"]
        ):
            raise Conflict("Unknown or changed source")
        if args.expected_scan_sha256 and args.expected_scan_sha256 != original["source"]:
            raise ValueError("Annotation does not match this job's scan")
        if args.out and args.out.resolve().is_relative_to(store.root):
            raise ValueError("Keep offline grades outside the worker data directory")
        if not args.policy.strip():
            raise ValueError("A non-empty annotation policy is required")
        anchors = []
        if args.anchors:
            anchors = json.loads(args.anchors.read_bytes())
            if (
                not isinstance(anchors, list)
                or not 1 <= len(anchors) <= 50000
                or any(
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(not isinstance(pt, list) or len(pt) != 2 for pt in pair)
                    for pair in anchors
                )
            ):
                raise ValueError("Anchors must be 1 to 50,000 point pairs")
        scores = evaluate_pair(
            path / "mask.png",
            args.reference,
            source=args.source,
            sheet=original["name"],
            scan_sha256=original["source"],
            policy=args.policy.strip(),
            split="fixture" if args.source in ("synthetic", "replay") else "dev",
            anchors=anchors,
            review_px=args.review_px,
        )
        job = public_job(store, args.job)
        result = {
            "job": job["id"],
            "workflow": job["workflow"],
            "mode": job["mode"],
            "revision_scored": 1,
            "latest_revision": job["revision"],
            "manifest_sha256": current["manifest"],
            "scan_binding": "external_digest" if args.expected_scan_sha256 else "operator_asserted",
            "anchors_sha256": digest(args.anchors) if args.anchors else None,
            "api_estimated_usd": job["spent_usd"],
            "pending_usd": job["pending_usd"],
            "requests": job["requests"],
            "to_draft_s": job["metrics"]["to_draft_s"],
            "trajectory_pass": job["metrics"]["trajectory_pass"],
            "scores": scores,
            "release_decision": None,
        }
        if args.out:
            with args.out.open("xb") as out:
                out.write(json_bytes(result) + b"\n")
        return result
    if args.cmd == "evaluate":
        result = evaluate_manifest(args.manifest, review_px=args.review_px)
        if args.out:
            args.out.write_bytes(json_bytes(result) + b"\n")
            return result["summary"]
        return result
    if args.cmd == "bind":
        if args.original_sha256 != digest(args.scan):
            raise ValueError("Wrong source for this inventory")
        size, _ = artifacts.inspect_input(args.scan)
        from .contracts import load_inventory

        inv = load_inventory(json.loads(args.inventory.read_bytes()), size)
        with args.out.open("xb") as out:
            out.write(json_bytes({"source_sha256": args.original_sha256, "inventory": inv}))
        return {"sha256": digest(args.out)}
    if args.cmd == "verify":
        return artifacts.verify_bundle(args.archive)
    if args.cmd == "token-hash":
        token = getpass.getpass("Access token, at least 32 random characters: ")
        if len(token) < 32 or not token.isascii() or any(s.isspace() for s in token):
            raise ValueError("Use a high-entropy ASCII token without whitespace")
        return {"token_sha256": hashlib.sha256(token.encode()).hexdigest()}
    changes = {"data": args.data} if args.data else {}
    if getattr(args, "port", None) is not None:
        if not 0 <= args.port <= 65535:
            raise ValueError("Port must be between 0 and 65535")
        changes["port"] = args.port
    if hasattr(args, "transport"):
        changes["transport"] = args.transport
    settings = Settings.load(**changes)
    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(
            create_app(settings, embedded=not args.no_worker, seed=args.demo),
            host=settings.host,
            port=settings.port,
            access_log=False,
            proxy_headers=False,
            server_header=False,
        )
        return
    store = Store(settings)
    actor = "cli:" + getpass.getuser()
    if args.cmd == "worker":
        from .worker import worker

        return worker(store)
    if args.cmd == "stats":
        return summary(store)
    if args.cmd == "self-review":
        job = artifacts.submit_self_review(
            store,
            args.parent,
            actor,
            args.idempotency_key,
            cap=args.cap_usd,
            confirm=args.confirm_paid,
            model=args.model,
            effort=args.effort,
        )
        return {"job": job, "state": store.job(job)["state"]}
    if args.cmd == "submit":
        with args.scan.open("rb") as f:
            job = artifacts.submit(
                store,
                f,
                args.name,
                args.mode,
                actor,
                args.idempotency_key,
                replay=args.replay.read_bytes() if args.replay else None,
                model=args.model,
                effort=args.effort,
                strategy=args.strategy,
                cap=args.cap_usd,
                confirm=args.confirm_paid,
            )
        return {"job": job, "state": store.job(job)["state"]}
    if args.cmd in {"demo", "process"}:
        from .worker import run_one

        job = (
            artifacts.example(
                store, actor, args.idempotency_key or "demo-" + workflow_version()[:16]
            )
            if args.cmd == "demo"
            else args.job
        )
        run_one(store, job)
        data = public_job(store, job)
        print(
            json.dumps(
                {
                    key: data[key]
                    for key in (
                        "id",
                        "state",
                        "revision",
                        "error",
                        "spent_usd",
                        "pending_usd",
                        "metrics",
                    )
                },
                indent=2,
            )
        )
        if data["state"] in {"failed", "needs_check", "queued", "cancelled"}:
            raise SystemExit(2)
        return
    if args.cmd == "inspect":
        return public_job(store, args.job)
    if args.cmd in {"cancel", "retry"}:
        if (
            args.cmd == "retry"
            and store.job(args.job)["mode"] != "replay"
            and not (args.confirm_paid and settings.live)
        ):
            raise Conflict("Retry requires live mode and explicit confirmation")
        store.control(args.job, actor, args.cmd)
        return {"state": store.job(args.job)["state"]}
    if args.cmd == "reconcile":
        charged = 0 if args.charged_usd == "0" else dollars(args.charged_usd)
        if charged > 100000 * USD:
            raise ValueError("Unexpected charge")
        return {"job": store.reconcile(args.request_id, actor, charged, args.receipt)}
    if args.cmd == "export":
        with artifacts.deliver(store, args.job) as src:
            verified = artifacts.verify_bundle(src)
            src.seek(0)
            with args.destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        return verified
    raise ValueError("Unsupported command")


def main():
    os.umask(0o077)
    args = parser().parse_args()
    try:
        result = execute(args)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (Conflict, ValueError, RuntimeError, OSError, KeyError, ArithmeticError) as e:
        print(
            f"streetops: {e}"
            if type(e) in {ValueError, Conflict, RuntimeError}
            else "streetops: " + type(e).__name__,
            file=sys.stderr,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
