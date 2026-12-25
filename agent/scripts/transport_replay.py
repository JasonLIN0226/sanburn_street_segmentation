"""Offline A03 comparison. Reuse both checked proposals on the same source, never a new inference."""

from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
import threading
from contextlib import closing, contextmanager
from pathlib import Path

import httpx
from websockets.sync.client import connect
from websockets.sync.server import serve

from scripts.pilot_ids import local_pilot
from streetops.artifacts import submit, verify
from streetops.config import MODEL, Settings, default_data, workflow_version
from streetops.masks import digest
from streetops.metrics import public_job
from streetops.provider import ENDPOINT, Gateway
from streetops.store import Store
from streetops.worker import run_one

REPORTS = Path(__file__).resolve().parents[1] / "evaluation/reports"


class Offline(Settings):
    def credentials(self):
        return "loopback-only"


def archive(workspace):
    trial = json.loads((REPORTS / "ny2-a03.json").read_bytes())["trial"]
    job = local_pilot(workspace, trial)
    uri = (workspace.resolve() / "streetops.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            "SELECT step,signature,usage,result FROM calls WHERE job=? AND state='done' ORDER BY started",
            (job,),
        ).fetchall()
    source = workspace / "cases" / job / "input"
    if (
        len(rows) != 2
        or digest(source) != trial["scores"]["scan_sha256"]
        or [r[0] for r in rows] != ["sheet.0.0", "sheet.1.0"]
    ):
        raise ValueError("Unmatched A03 source or checkpoints")
    return trial, source, rows


class Recorded:
    """Serve private function arguments only on a disposable local connection."""

    def __init__(self, rows):
        self.rows = rows
        self.index = 0
        self.frames = []
        self.first = None

    def respond(self, body):
        _, _, usage, raw = self.rows[self.index]
        call = json.loads(raw)
        usage = json.loads(usage)
        if self.index == 0:
            if call["name"] != "view_source_details" or len(call["arguments"]["regions"]) != 4:
                raise ValueError("Expected the four archived regions")
            self.first = body
        if self.index == 1:
            if call["name"] != "record_sheet" or body["tools"] != self.first["tools"]:
                raise ValueError("Sheet contract changed")
            if body.get("type") == "response.create":
                (item,) = body["input"]
                if (
                    body["previous_response_id"] != "resp_replay_0"
                    or item["call_id"] != "call_replay_0"
                    or item["type"] != "function_call_output"
                    or len(item["output"]) != 8
                ):
                    raise ValueError("Continuation did not supply exactly four crops and captions")
        self.index += 1
        return {
            "model": MODEL,
            "status": "completed",
            "service_tier": "default",
            "id": f"resp_replay_{self.index - 1}",
            "output": [
                dict(
                    type="function_call",
                    call_id=f"call_replay_{self.index - 1}",
                    name=call["name"],
                    arguments=json.dumps(call["arguments"]),
                )
            ],
            "usage": {
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "input_tokens_details": {
                    "cached_tokens": usage["cached_tokens"],
                    "cache_write_tokens": usage["cache_write_tokens"],
                    "cache_write_tokens_details": {
                        "ttl_30m_tokens": usage["cache_write_30m_tokens"]
                    },
                },
            },
        }

    def request(self, req):
        self.frames.append(len(req.content))
        if str(req.url) == ENDPOINT + "/input_tokens":
            tokens = json.loads(self.rows[self.index][2])["input_tokens"]
            return httpx.Response(200, json={"input_tokens": tokens})
        if str(req.url) != ENDPOINT:
            raise ValueError("Unexpected address")
        return httpx.Response(200, json=self.respond(json.loads(req.content)))

    def respond_ws(self, ws):
        for _ in self.rows:
            data = ws.recv(timeout=60, decode=False)
            self.frames.append(len(data))
            response = self.respond(json.loads(data))
            ws.send(json.dumps({"type": "response.completed", "response": response}))

    @contextmanager
    def loopback(self):
        with serve(
            self.respond_ws, "127.0.0.1", 0, max_size=64 * 1024 * 1024, compression=None
        ) as server:
            bg = threading.Thread(target=server.serve_forever, daemon=True)
            bg.start()
            try:
                port = server.socket.getsockname()[1]
                yield lambda: connect(
                    f"ws://127.0.0.1:{port}", proxy=None, legacy=True, compression=None
                )
            finally:
                server.shutdown()
                bg.join(timeout=5)


def simulate(trial, source, rows, channel):
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Offline(Path(tmp), live=True, transport=channel))
        with source.open("rb") as f:
            job = submit(store, f, "Frozen A03", "initial", "fixture", "example", confirm=True)
        mock = Recorded(rows)
        with mock.loopback() as dial:

            def gateway(db, item):
                return Gateway(db, item, dial=dial, transport=httpx.MockTransport(mock.request))

            state = run_one(store, job, gateway_factory=gateway)
        public = public_job(store, job)
        if state != "review" or mock.index != 2 or public["pending_usd"]:
            raise RuntimeError("Incomplete offline simulation")
        with store.connection() as db:
            actual = db.execute(
                "SELECT step,signature FROM calls WHERE job=? ORDER BY started", (job,)
            ).fetchall()
        if [tuple(v) for v in actual] != [v[:2] for v in rows]:
            raise ValueError("Logical inputs differ from frozen A03")
        folder = verify(store, job, store.revision(job, 1))
        if digest(folder / "mask.png") != trial["scores"]["prediction_sha256"]:
            raise ValueError("Mask changed")
        transfers = [ev["data"] for ev in public["events"] if ev["kind"] == "transfer"]
        if mock.frames != [ev["json_bytes"] for ev in transfers] or [
            ev["images"] for ev in transfers
        ] != ([13, 13, 4] if channel == "websocket" else [13, 13, 17, 17]):
            raise ValueError("Unexpected transfer")
        return {
            "requests": transfers,
            "total_json_bytes": sum(mock.frames),
            "image_occurrences": sum(ev["images"] for ev in transfers),
            "logical_input_signatures_match": True,
            "mask_png_identical": True,
        }


def compare(workspace):
    trial, source, rows = archive(workspace)
    http, ws = [simulate(trial, source, rows, c) for c in ("http", "websocket")]
    return {
        "trial": trial["id"],
        "workflow": workflow_version(),
        "scope": "Offline reconstruction with archived A03 tool results. HTTP mock and loopback WebSocket. JSON payload bytes only, including count requests. No network overhead, latency, pricing or new model quality claim.",
        "paid_requests": 0,
        "pixels": trial["scores"]["size_wh"][0] * trial["scores"]["size_wh"][1],
        "prediction_sha256": trial["scores"]["prediction_sha256"],
        "http": http,
        "websocket": ws,
        "total_fraction_saved": 1 - ws["total_json_bytes"] / http["total_json_bytes"],
        "second_generation_fraction_saved": 1
        - ws["requests"][-1]["json_bytes"] / http["requests"][-1]["json_bytes"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    body = json.dumps(compare(args.data), indent=2) + "\n"
    if args.out:
        args.out.write_text(body)
    print(body)
