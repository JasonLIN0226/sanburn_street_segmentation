"""One compact sheet with a bounded chain of detail turns on a Responses socket."""

from __future__ import annotations

import json
import logging
import re
import socket
import time
from contextlib import suppress
from dataclasses import dataclass

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from .contracts import Details, native_details, prior_detail
from .detail_memory import fresh_strip
from .masks import MAX_SIDE, fingerprint, json_bytes

WS_ENDPOINT = "wss://api.openai.com/v1/responses"
# Never let application debug logging capture upgrade headers or visual inputs.
_PRIVATE = logging.Logger("streetops.socket.private")
_PRIVATE.disabled = True


def open_socket(authorization):
    # Supplying a pre-connected socket also disables redirect following in websockets.
    tcp = socket.create_connection(("api.openai.com", 443), timeout=25)
    try:
        return connect(
            WS_ENDPOINT,
            sock=tcp,
            proxy=None,
            legacy=True,
            additional_headers={"Authorization": authorization},
            compression=None,
            logger=_PRIVATE,
            open_timeout=25,
            close_timeout=3,
            ping_interval=20,
            ping_timeout=60,
            max_size=4 * 1024 * 1024,
        )
    except BaseException:
        tcp.close()
        raise


class MissingParent(Exception):
    """The provider explicitly rejected this turn before starting generation."""


class Unconfirmed(Exception):
    """A request may already have reached the model. Do not retry it."""


class Throttled(Exception):
    """Explicit pre-generation rate limit. No response event has started."""


class Refused(Exception):
    """A response.create was rejected before generation."""


class QuotaRefused(Refused):
    """Explicit quota rejection before the first response event."""


def receive(ws, timeout=480):
    deadline = time.monotonic() + timeout
    started = False
    response_id = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Unconfirmed
        event = json.loads(ws.recv(timeout=remaining))
        kind = event["type"]
        if event.get("stream_id") is not None:
            raise Unconfirmed
        if kind == "error":
            error = event.get("error", {})
            # A confirmed 4xx can be released. Never infer rejection from a timeout,
            # a partial response, a generic protocol error or an error message.
            if not started and event.get("status") in (400, 401, 403, 404, 413, 422, 429):
                if error.get("code") == "previous_response_not_found" and event["status"] in (
                    400,
                    404,
                ):
                    raise MissingParent
                if event["status"] == 429:
                    from .scheduling import RATE_CODES

                    code = error.get("code") or error.get("type")
                    if code in RATE_CODES:
                        raise Throttled
                    if code == "insufficient_quota":
                        raise QuotaRefused
                raise Refused
            raise Unconfirmed
        if kind in ("response.completed", "response.failed", "response.incomplete"):
            obj = event["response"]
            if not isinstance(obj, dict) or (
                response_id is not None and obj.get("id") != response_id
            ):
                raise Unconfirmed
            if kind != "response.completed":
                obj["status"] = "failed"
            return obj
        if kind.startswith("response."):
            started = True
            if kind == "response.created":
                if response_id is not None:
                    raise Unconfirmed
                response_id = event["response"]["id"]
                if not isinstance(response_id, str) or not response_id:
                    raise Unconfirmed


def _fragments(call):
    # Bind extra fragments and native reuse to the normalized tool arguments.
    # A malformed crop request must remain eligible for ordinary repair.
    if call.get("name") == "view_source_details" and "arguments" in call:
        try:
            asked = Details.model_validate_json(call["arguments"])
            views = native_details(asked, (MAX_SIDE, MAX_SIDE))
        except ValueError:
            return None
        return fingerprint([r.model_dump() for r in views.regions])
    return None


def _prior_boxes(prefix):
    # A thumbnail, survey tile or earlier reference cannot stand in for a native view.
    for label, view in zip(prefix, prefix[1:], strict=False):
        if (
            label.get("type") != "input_text"
            or view.get("type") != "input_image"
            or view.get("detail") != "high"
        ):
            continue
        try:
            info = json.loads(label["text"])
        except ValueError:
            continue
        if isinstance(info, dict) and info.get("native") is True and "box" in info:
            yield info["box"]


def _insert_reused(prefix, receipt, expected):
    info = json.loads(receipt["text"])
    if (
        not isinstance(info, dict)
        or set(info) != {"reuse_native", "detail_rounds_remaining"}
        or type(info["detail_rounds_remaining"]) is not int
        or not 0 <= info["detail_rounds_remaining"] <= 2
    ):
        raise ValueError("Invalid reuse receipt")
    links = info["reuse_native"]
    if not isinstance(links, list) or not 1 <= len(links) <= 8:
        raise ValueError("Missing native links")
    previous = list(_prior_boxes(prefix))
    last = -1
    for link in links:
        if not isinstance(link, dict) or set(link) != {"index", "box", "question", "inside"}:
            raise ValueError("Invalid native link")
        slot = link["index"]
        if type(slot) is not int or not last < slot <= len(expected):
            raise ValueError("Invalid native index")
        box = link["box"]
        if not isinstance(box, list) or len(box) != 4 or not all(type(n) is int for n in box):
            raise ValueError("Invalid native rectangle")
        prev = prior_detail(box, previous)
        if prev is None or prev != link["inside"]:
            raise ValueError("Native reference is not in the supplied context")
        expected.insert(slot, dict(box=link["box"], question=link["question"]))
        last = slot


@dataclass(frozen=True)
class Parent:
    response_id: str
    call_id: str
    prefix: str
    size: int
    tokens: int

    tool: str
    arguments_digest: str | None
    fragments: str | None = None

    @classmethod
    def capture(cls, body, response, call, usage, *, repaired=False):
        ids = (response.get("id"), call.get("call_id"))
        if not all(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,256}", s) for s in ids):
            return None
        parts = body["input"][1]["content"]
        # The validator receipt belongs to the rejected turn only. Subsequent
        # logical requests retain the actual pixels, not that transient suffix.
        if repaired:
            parts = parts[:-1]
        return cls(
            *ids,
            _prefix(body, parts),
            len(parts),
            usage["input_tokens"] + usage["output_tokens"],
            call.get("name", "view_source_details"),
            fingerprint(json.loads(call["arguments"])) if "arguments" in call else None,
            _fragments(call),
        )

    def followup(self, body, *, repair=False):
        parts = body["input"][1]["content"]
        if self.prefix != _prefix(body, parts[: self.size]):
            raise ValueError("Changed source context")
        delta = parts[self.size :]
        header = []
        if repair:
            if len(delta) != 1 or delta[0].get("type") != "input_text":
                raise ValueError("Expected a single validator receipt")
            info = json.loads(delta[0]["text"])
            if (
                not isinstance(info, dict)
                or set(info) != {"validation_error", "previous_attempt", "instruction"}
                or fingerprint(info["previous_attempt"]) != self.arguments_digest
            ):
                raise ValueError("Correction does not match the last tool result")
            # The previous function call is already present on the socket.
            del info["previous_attempt"]
            header = [{"type": "input_text", "text": json.dumps(info, ensure_ascii=False)}]
            delta = []
        elif self.tool == "record_network":
            # The live parent retains the index. Keep its complete receipt in the
            # logical prompt for cold recovery, but transmit just the new checks.
            if not delta or delta[0].get("type") != "input_text":
                raise ValueError("Missing network receipt")
            info = json.loads(delta[0]["text"])
            if (
                not isinstance(info, dict)
                or info.get("phase") != "trace"
                or not isinstance(info.get("network"), dict)
                or fingerprint(info.pop("network")) != self.arguments_digest
            ):
                raise ValueError("Network receipt does not match its source")
            header = [{"type": "input_text", "text": json.dumps(info, ensure_ascii=False)}]
            delta = delta[1:]
        elif self.tool == "record_source_batch":
            if not delta or delta[0].get("type") != "input_text":
                raise ValueError("Missing batch receipt")
            info = json.loads(delta[0]["text"])
            if (
                not isinstance(info, dict)
                or not info.get("batch_receipt")
                or info.get("phase") not in ("read", "plan")
            ):
                raise ValueError("Invalid batch receipt")
            saved = info.pop("saved_observations", None)
            if not isinstance(saved, list) or not 1 <= len(saved) <= 4:
                raise ValueError("Missing batch observations")
            info["recorded_tiles"] = [note["tile_id"] for note in saved]
            header = [{"type": "input_text", "text": json.dumps(info, ensure_ascii=False)}]
            delta = delta[1:]
            if bool(delta) != (info["phase"] == "read"):
                raise ValueError("A read batch must include source windows")
        elif self.tool != "view_source_details":
            raise ValueError("A final plan can only be followed by a correction")
        elif len(delta) % 2 and self.fragments and delta[0].get("type") == "input_text":
            header, delta = delta[:1], delta[1:]
        if (
            (not delta and not header)
            or len(delta) > (16 if self.fragments else 8)
            or len(delta) % 2
            or any(
                t["type"] != "input_text" or i["type"] != "input_image" or i["detail"] != "high"
                for t, i in zip(delta[::2], delta[1::2], strict=True)
            )
        ):
            raise ValueError("Expected one to four captioned detail crops or source windows")
        reuse = bool(header) and not repair and self.tool == "view_source_details"
        strip = (
            any("requested_box" in t["text"] for t in delta[::2])
            and self.tool == "view_source_details"
        )
        if len(delta) > 8 or reuse or strip:
            labels = [json.loads(t["text"]) for t in delta[::2]]
            if strip:
                prior = list(_prior_boxes(parts[: self.size]))
                for t in labels:
                    if isinstance(t, dict) and "requested_box" in t:
                        original = t["requested_box"]
                        if (
                            not isinstance(original, list)
                            or len(original) != 4
                            or not all(type(x) is int for x in original)
                            or fresh_strip(original, prior)
                            != (t.get("box"), t.get("previous_native_box"))
                        ):
                            raise ValueError("Invalid native strip reference")
                        t["box"] = original
            expected = [
                dict(box=t.get("box"), question=t.get("question"))
                for t in labels
                if isinstance(t, dict) and t.get("native") is True
            ]
            if len(expected) != len(labels):
                raise ValueError("Detail fragments must carry native boxes")
            if reuse:
                _insert_reused(parts[: self.size], header[0], expected)
            if fingerprint(expected) != self.fragments:
                raise ValueError("Detail fragments must match the exact requested fields")
        # A conservative local allowance, not a provider count. Every added
        # image is bounded by 2304 px per axis, including fitted detail views.
        allowance = (
            self.tokens + 4096 + 16384 * (len(delta) // 2) + len(json_bytes(header + delta[::2]))
        )
        return {
            "previous_response_id": self.response_id,
            "input": [
                {"type": "function_call_output", "call_id": self.call_id, "output": header + delta}
            ],
        }, allowance


def _prefix(body, parts):
    return fingerprint(
        [
            body["model"],
            body["reasoning"],
            body["tools"],
            body["parallel_tool_calls"],
            body["input"][0],
            parts,
        ]
    )


class SheetSession:
    def __init__(self, dial):
        self.dial = dial
        self.socket = None
        self.parent = None

    def open(self):
        try:
            self.socket = self.dial()
        except (OSError, WebSocketException, ValueError):
            return False
        return True

    def exchange(self, payload):
        try:
            self.socket.send(payload, text=True)
            return receive(self.socket)
        except (
            OSError,
            WebSocketException,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RecursionError,
        ):
            raise Unconfirmed from None

    def close(self):
        self.parent = None
        if self.socket is not None:
            with suppress(OSError, WebSocketException):
                self.socket.close()
            self.socket = None
