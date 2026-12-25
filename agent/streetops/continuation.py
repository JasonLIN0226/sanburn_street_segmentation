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

from .masks import fingerprint, json_bytes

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


class Refused(Exception):
    """A response.create was rejected before generation."""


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


@dataclass(frozen=True)
class Parent:
    response_id: str
    call_id: str
    prefix: str
    size: int
    tokens: int

    @classmethod
    def capture(cls, body, response, call, usage):
        ids = (response.get("id"), call.get("call_id"))
        if not all(isinstance(s, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,256}", s) for s in ids):
            return None
        parts = body["input"][1]["content"]
        return cls(
            *ids, _prefix(body, parts), len(parts), usage["input_tokens"] + usage["output_tokens"]
        )

    def followup(self, body):
        parts = body["input"][1]["content"]
        if self.prefix != _prefix(body, parts[: self.size]):
            raise ValueError("Changed source context")
        delta = parts[self.size :]
        if (
            not 2 <= len(delta) <= 8
            or len(delta) % 2
            or any(
                t["type"] != "input_text" or i["type"] != "input_image" or i["detail"] != "high"
                for t, i in zip(delta[::2], delta[1::2], strict=True)
            )
        ):
            raise ValueError("Expected one to four captioned detail crops")
        # Deliberately conservative local allowance, NOT a provider token count.
        # Only the already validated <=2304 px per side tool can add pixels here.
        # Reserve 16k per crop plus one token per caption byte and framing headroom.
        allowance = self.tokens + 4096 + 16384 * (len(delta) // 2) + len(json_bytes(delta[::2]))
        return {
            "previous_response_id": self.response_id,
            "input": [{"type": "function_call_output", "call_id": self.call_id, "output": delta}],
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
