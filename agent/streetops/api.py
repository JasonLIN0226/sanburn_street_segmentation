"""Local workbench and API. Execution and approval are separate capabilities."""

from __future__ import annotations

import hashlib
import hmac
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import artifacts
from .config import MAX_INVENTORY, MAX_UPLOAD, ROOT, USD, Settings, dollars, workflow_version
from .contracts import Correction, Decision
from .metrics import prometheus, public_job, summary
from .store import Conflict, QueueFull, Store
from .worker import worker

ASSETS = ROOT / "web"
Idem = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def authenticate(request, users):
    if not users:
        return "local", "admin"
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer ") and len(auth) < 512:
        sha = hashlib.sha256(auth[7:].encode()).hexdigest()
        for name, account in users.items():
            if hmac.compare_digest(sha, account["token_sha256"]):
                return name, account["role"]
    raise HTTPException(401, "Sign in with a workspace access token")


def actor(request, role=None):
    who, actual = request.state.identity
    if role and actual not in {role, "admin"}:
        raise HTTPException(403, f"This action requires the {role} role")
    return who


def error(detail, status):
    return JSONResponse({"detail": detail}, status_code=status)


def create_app(settings: Settings | None = None, *, embedded=True, seed=False):
    settings = settings or Settings.load()
    users = settings.users()
    store = Store(settings)

    @asynccontextmanager
    async def lifespan(app):
        if seed and not store.jobs(1):
            artifacts.example(store, "demo", "bundled-" + workflow_version()[:16])
        stop = threading.Event()
        if embedded:
            thread = threading.Thread(target=worker, args=(store, stop), daemon=True)
            app.state.thread = thread
            thread.start()
        try:
            yield
        finally:
            if embedded:
                stop.set()
                thread.join(timeout=8)

    app = FastAPI(
        title="Sanborn StreetOps",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.store = store
    app.mount("/assets", StaticFiles(directory=ASSETS), name="web")
    if not users:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

    @app.middleware("http")
    async def security(request: Request, call_next):
        if request.url.path.startswith("/api/") or request.url.path == "/metrics":
            try:
                request.state.identity = authenticate(request, users)
            except HTTPException as e:
                return error(e.detail, e.status_code)
            if request.method not in ("GET", "HEAD"):
                if request.headers.get("X-StreetOps") != "1" or request.headers.get(
                    "sec-fetch-site", "same-origin"
                ) not in ("same-origin", "none"):
                    return error("Same-origin action header required", 403)
                length = request.headers.get("content-length", "")
                if (
                    not length.isdigit()
                    or len(length) > 12
                    or request.headers.get("transfer-encoding")
                ):
                    return error("Known content length required", 411)
                max_body = (
                    MAX_UPLOAD + MAX_INVENTORY + 65536
                    if request.url.path == "/api/jobs"
                    else 2 * 1024 * 1024
                )
                if int(length) > max_body:
                    return error("Request exceeds size limit", 413)
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Resource-Policy": "same-origin",
                "X-Frame-Options": "DENY",
            }
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return error("Invalid input. Check the request format and required fields.", 422)

    @app.exception_handler(ValueError)
    async def value(request, exc):
        return error(str(exc)[:200] if type(exc) is ValueError else "Invalid data or shape", 422)

    @app.exception_handler(QueueFull)
    async def overloaded(request, exc):
        response = error(str(exc), 503)
        response.headers["Retry-After"] = "30"
        return response

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return error(str(exc), 409)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return error("Resource not found", 404)

    @app.get("/")
    def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/healthz")
    def health():
        with store.connection() as con:
            con.execute("SELECT 1 FROM settings").fetchone()
        if embedded and (not hasattr(app.state, "thread") or not app.state.thread.is_alive()):
            raise HTTPException(503, "Worker unavailable")
        return {"status": "ready"}

    @app.get("/api/session")
    def session(request: Request):
        who, role = request.state.identity
        return {
            "actor": who,
            "role": role,
            "live": settings.live,
            "job_cap_usd": settings.job_cap / USD,
            "embedded": embedded,
            "workflow": workflow_version(),
        }

    @app.get("/api/pilot")
    def pilot():
        # Versioned, redacted evidence. No access to the worker, active jobs or private labels.
        return FileResponse(ROOT / "pilot-card.json", media_type="application/json")

    @app.get("/api/summary")
    def stats():
        return summary(store)

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(prometheus(summary(store)), media_type="text/plain; version=0.0.4")

    @app.get("/api/jobs")
    def jobs(limit: int = 100, offset: int = 0):
        if not 1 <= limit <= 200 or offset < 0:
            raise ValueError("Invalid page size or offset")
        from .metrics import trial_label

        rows = store.jobs(limit + 1, offset)
        if rows:
            with store.connection() as con:
                ids = [e["id"] for e in rows]
                placeholders = ",".join("?" for _ in ids)
                details = {
                    e["id"]: dict(e)
                    for e in con.execute(
                        f"""SELECT id,idem,json_extract(config,'$.workflow') AS workflow,
                  COALESCE(json_extract(config,'$.route'),CASE WHEN mode='replay' THEN 'replay' ELSE 'staged' END) AS route
                  FROM jobs WHERE id IN ({placeholders})""",
                        ids,
                    )
                }
            for e in rows:
                e.update(details[e["id"]])
                e["trial_label"] = trial_label(e)
                del e["idem"]
        return {
            "jobs": [
                {
                    **{k: v for k, v in row.items() if k not in ("pending", "spent")},
                    "spent_usd": row["spent"] / USD,
                    "pending_usd": row["pending"] / USD,
                }
                for row in rows[:limit]
            ],
            "more": len(rows) > limit,
        }

    @app.post("/api/demo", status_code=202)
    def demo(request: Request, idem: Idem):
        return {"id": artifacts.example(store, actor(request, "operator"), idem)}

    @app.post("/api/jobs", status_code=202)
    def submit(
        request: Request,
        idem: Idem,
        name: Annotated[str, Form()],
        mode: Annotated[Literal["replay", "initial", "max"], Form()],
        scan: Annotated[UploadFile, File()],
        replay: Annotated[UploadFile | None, File()] = None,
        cap_usd: Annotated[str | None, Form()] = None,
        confirm: Annotated[bool, Form()] = False,
    ):
        user = actor(request, "operator")
        try:
            cap = dollars(cap_usd) if cap_usd else None
        except ArithmeticError:
            raise ValueError("Invalid job budget") from None
        return {
            "id": artifacts.submit(
                store,
                scan.file,
                name,
                mode,
                user,
                idem,
                cap=cap,
                confirm=confirm,
                replay=replay.file.read(MAX_INVENTORY + 1) if replay else None,
            )
        }

    @app.post("/api/jobs/{job}/self-review", status_code=202)
    def self_review(
        job: str,
        request: Request,
        idem: Idem,
        cap_usd: Annotated[str, Form()],
        confirm: Annotated[bool, Form()] = False,
    ):
        user = actor(request, "operator")
        try:
            cap = dollars(cap_usd)
        except ArithmeticError:
            raise ValueError("Invalid self-review budget") from None
        return {
            "id": artifacts.submit_self_review(store, job, user, idem, cap=cap, confirm=confirm)
        }

    @app.get("/api/jobs/{job}")
    def detail(job: str):
        return public_job(store, job)

    @app.post("/api/jobs/{job}/control/{action}")
    def control(request: Request, job: str, action: Literal["cancel", "retry"]):
        who = actor(request, "operator")
        if action == "retry" and store.job(job)["mode"] != "replay" and not settings.live:
            raise Conflict("Enable live inference explicitly before retrying")
        store.control(job, who, action)
        return {"state": store.job(job)["state"]}

    @app.post("/api/jobs/{job}/corrections")
    def correction(request: Request, job: str, body: Correction):
        return {"revision": artifacts.correct(store, job, actor(request, "reviewer"), body)}

    @app.post("/api/jobs/{job}/decisions")
    def decide(request: Request, job: str, body: Decision):
        return {"state": artifacts.decide(store, job, actor(request, "reviewer"), body)}

    @app.get("/api/jobs/{job}/revisions/{rev}/files/{name}")
    def image(job: str, rev: int, name: str):
        row = store.revision(job, rev)
        folder = artifacts.verify(store, job, row, name)
        return FileResponse(
            folder / name, headers={"ETag": '"' + row["meta"]["mask_sha256"] + "-" + name + '"'}
        )

    @app.get("/api/jobs/{job}/revisions/{rev}/layer/{name}")
    def layer(job: str, rev: int, name: Literal["mask.png", "preview-mask.png", "ink-center.png"]):
        """Browser-only, indexed-color PNG with transparent background. Keep binary exports intact."""
        import io

        from fastapi.responses import Response
        from PIL import Image

        row = store.revision(job, rev)
        folder = artifacts.verify(store, job, row, name)
        body = io.BytesIO()
        with Image.open(folder / name) as mask:
            mask.putpalette([0, 0, 0] * 255 + [4, 134, 186])
            mask.save(body, "PNG", transparency=0, compress_level=2)
        return Response(body.getvalue(), media_type="image/png")

    @app.get("/api/jobs/{job}/release")
    def release(job: str):
        file = artifacts.deliver(store, job)

        def read():
            try:
                while data := file.read(1024 * 1024):
                    yield data
            finally:
                file.close()

        return StreamingResponse(
            read(),
            media_type="application/zip",
            background=BackgroundTask(file.close),
            headers={"Content-Disposition": f'attachment; filename="streetops-{job[:12]}.zip"'},
        )

    return app
