"""Exercise a packaged API and a dedicated offline worker in a disposable workspace."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx


@contextmanager
def service(exe, cwd, env, *parts):
    with subprocess.Popen([exe, *parts], cwd=cwd, env=env, stdin=subprocess.DEVNULL) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(5)
                    raise
            if proc.returncode not in (0, -signal.SIGTERM):
                raise RuntimeError(f"Service exited {proc.returncode}")


def eventually(get, valid, processes, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if any(x.poll() is not None for x in processes):
            raise RuntimeError("Premature service exit")
        try:
            result = get()
            if valid(result):
                return result
        except httpx.ConnectError:
            pass
        time.sleep(0.1)
    raise RuntimeError("Service did not reach expected state")


def smoke(executable):
    with tempfile.TemporaryDirectory(prefix="streetops-smoke-") as directory, ExitStack() as stack:
        root = Path(directory)
        cfg = root / "permissions.json"
        keys = {role: secrets.token_urlsafe(32) for role in ("viewer", "reviewer", "operator")}
        cfg.write_text(
            json.dumps(
                {
                    k: dict(role=k, token_sha256=hashlib.sha256(v.encode()).hexdigest())
                    for k, v in keys.items()
                }
            )
        )
        cfg.chmod(0o600)
        # No API credentials, telemetry or external networking in this test.
        env = {
            k: os.environ[k]
            for k in ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL")
            if k in os.environ
        }
        # Local editable .pth files can be skipped by macOS. A separately installed
        # wheel must still work without any access to modules from this checkout.
        project = Path(__file__).resolve().parents[1]
        if (project / ".venv" / "bin" / "streetops").resolve() == Path(executable).resolve():
            env["PYTHONPATH"] = str(project)
        env.update(
            STREETOPS_HOST="127.0.0.1", STREETOPS_LIVE="0", STREETOPS_DATA=str(root / "state")
        )
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        api = stack.enter_context(
            service(
                executable,
                root,
                dict(env, STREETOPS_USERS_FILE=str(cfg)),
                "serve",
                "--no-worker",
                "--port",
                str(port),
            )
        )
        c = stack.enter_context(
            httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=20)
        )
        eventually(lambda: c.get("/healthz"), lambda r: r.status_code == 200, [api])

        def headers(role):
            return {
                "Authorization": "Bearer " + keys[role],
                "X-StreetOps": "1",
                "Idempotency-Key": "repeat-upload",
            }

        view = headers("viewer")
        assert c.get("/api/jobs").status_code == 401
        assert c.post("/api/demo", headers=view).status_code == 403
        assert c.get("/assets/workspace.js").status_code == 200
        assert c.get("/assets/evals.js").status_code == 200
        assert c.get("/api/pilot").status_code == 401
        pilot = c.get("/api/pilot", headers=view).raise_for_status().json()
        assert len(pilot["metrics"]) == 45 and pilot["release"] == "blocked"
        assert c.get("/api/session", headers=view).json()["embedded"] is False
        with ThreadPoolExecutor(max_workers=4) as pool:
            calls = list(
                pool.map(
                    lambda _: (
                        c.post("/api/demo", headers=headers("operator"))
                        .raise_for_status()
                        .json()["id"]
                    ),
                    range(4),
                )
            )
        assert len(set(calls)) == 1
        path = "/api/jobs/" + calls[0]

        def job():
            return c.get(path, headers=view).raise_for_status().json()

        assert job()["state"] == "queued"
        worker = stack.enter_context(service(executable, root, env, "worker"))
        result = eventually(job, lambda j: j["state"] == "review", [worker, api])
        assert (
            result["attempt"] == 1
            and result["revision"] == 1
            and result["metrics"]["trajectory_pass"]
        )
        assert c.get(path + "/release", headers=view).status_code == 409
        assert len(c.get("/api/jobs", headers=view).json()["jobs"]) == 1
        assert "streetops_ledger_spent_usd 0" in c.get("/metrics", headers=view).text
        payload = dict(
            revision=1,
            mask_sha256=result["candidate"]["mask_sha256"],
            action="approve",
            note="Automated isolated test only",
            active_seconds=None,
            acknowledged=[x["id"] for x in result["candidate"]["alerts"]],
        )
        assert (
            c.post(path + "/decisions", headers=headers("operator"), json=payload).status_code
            == 403
        )
        c.post(path + "/decisions", headers=headers("reviewer"), json=payload).raise_for_status()
        assert (
            c.post(path + "/decisions", headers=headers("reviewer"), json=payload).status_code
            == 409
        )
        archive = root / "bundle.zip"
        archive.write_bytes(c.get(path + "/release", headers=view).raise_for_status().content)
        proof = json.loads(
            subprocess.check_output([executable, "verify", archive], cwd=root, env=env)
        )
        assert proof["job"] == calls[0] and proof["revision"] == 1
        ledger = c.get("/api/summary", headers=view).json()["ledger"]
        assert ledger["requests"] == ledger["spent_usd"] == ledger["pending_usd"] == 0
        return dict(
            mode="isolated replay only",
            workflow=result["workflow"],
            concurrent_submissions=len(calls),
            unique_jobs=1,
            attempts=result["attempt"],
            archived_mask_sha256=result["candidate"]["mask_sha256"],
            api_requests=ledger["requests"],
            review="simulated approver in a throwaway test workspace",
            verified_revision=proof["revision"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", default=shutil.which("streetops"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.executable or not __debug__:
        parser.error("Run under an installed StreetOps environment with assertions enabled")
    result = smoke(str(Path(args.executable).resolve()))
    content = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(content + "\n")
    print(content)
