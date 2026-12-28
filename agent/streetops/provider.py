"""Metered OpenAI Responses transport with a bounded, job-local continuation.

Only the fixed service endpoint receives a bearer credential. Nothing sent by a model is
treated as a path, URL, executable expression or command. No SDK retry layer is hidden here.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from functools import lru_cache

import httpx
from opentelemetry import trace
from PIL import Image

from .config import EFFORT, GEOMETRY_MODES, LEAN_MODES, MODEL
from .continuation import (
    MissingParent,
    Parent,
    QuotaRefused,
    Refused,
    SheetSession,
    Throttled,
    Unconfirmed,
    open_socket,
)
from .masks import fingerprint, json_bytes
from .scheduling import RATE_CODES, Temporary, retry_after
from .store import InvalidCheckpoint, Limit, Store

ENDPOINT = "https://api.openai.com/v1/responses"
TRACER = trace.get_tracer("streetops.model")


class ProviderFailure(Exception):
    pass


class UnusableToolOutput(ProviderFailure):
    """A completed, metered request produced no valid tool payload."""


class ProviderQuota(ProviderFailure):
    """A confirmed refusal cannot be retried just because the queue is running."""

    def __init__(self):
        super().__init__("Provider quota exhausted before generation. Check the account.")


QUOTA_COOLDOWN = 300
OPTIONAL_FAILURES = (Limit, UnusableToolOutput, Temporary, ProviderQuota)


def skipped(agent, step, error):
    """Only optional stages with a validated input may keep an unchanged draft."""
    if isinstance(error, Temporary):
        reason = error.reason
    elif isinstance(error, ProviderQuota):
        reason = "provider_quota"
    elif isinstance(error, Limit):
        reason = "budget"
    else:
        reason = "invalid"
    agent.log("degraded", dict(step=step, reason=reason))
    return reason


def cost(usage: dict) -> int:
    """2026-12-25 standard GPT-6.2 Sol rates, in nanodollars. No fast tier or tools."""
    inp = usage["input_tokens"]
    out = usage["output_tokens"]
    details = usage.get("input_tokens_details") or {}
    read = details.get("cached_tokens", 0)
    write = details.get("cache_write_tokens", 0)
    breakdown = details.get("cache_write_tokens_details") or {}
    # Unknown write TTL is charged at the higher rate in our local ledger.
    short = breakdown.get("ttl_30m_tokens", 0)
    long = breakdown.get("ttl_12h_tokens", write - short)
    if (
        any(type(v) is not int or v < 0 for v in (inp, out, read, write, short, long))
        or read + write > inp
        or short + long != write
    ):
        raise ValueError("Invalid provider usage")
    input_rate = 2 if inp > 272_000 else 1
    output_price = 15_000 if inp > 272_000 else 10_000
    return (
        input_rate * ((inp - read - write) * 2000 + read * 100 + short * 2500 + long * 5000)
        + out * output_price
    )


def preflight(tokens, max_output):
    if type(tokens) is not int or not 0 < tokens <= 272_000 or not 0 < max_output <= 32768:
        raise Limit("Input/output outside this deployment's standard short-context limits")
    # Reserve all input at the 12h write price, plus a small margin around the count.
    reserve = math.ceil(tokens * 1.02) + 64
    if reserve > 272_000:
        raise Limit("Insufficient margin to long-context pricing")
    return reserve * 5000 + max_output * 10_000


def text(value):
    return {
        "type": "input_text",
        "text": value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
    }


def pixels(image, description):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=96, subsampling=0)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return [
        text(description),
        {
            "type": "input_image",
            "detail": "high",
            "image_url": "data:image/jpeg;base64," + encoded,
        },
    ]


@lru_cache(maxsize=32)
def blank_probe(size):
    """Cache only generated, single-bit blanks, never source pixels or credentials."""
    buf = io.BytesIO()
    Image.new("1", size).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def count_views(parts):
    """Substitute equal-sized blanks exclusively for our own high-detail JPEG views."""
    probes = 0
    prefix = "data:image/jpeg;base64,"
    for p in parts:
        if p.get("type") != "input_image" or p.get("detail") != "high":
            continue
        url = p.get("image_url", "")
        if not url.startswith(prefix):
            continue
        with Image.open(io.BytesIO(base64.b64decode(url[len(prefix) :], validate=True))) as im:
            if im.format == "JPEG" and max(im.size) <= 2304:
                p["image_url"] = blank_probe(im.size)
                probes += 1
    return probes


def overview(image, caption):
    reduced = image.copy()
    reduced.thumbnail((1600, 1800))
    return pixels(
        reduced, {"view": caption, "display_wh": list(reduced.size), "native_wh": list(image.size)}
    )


def _reason(response):
    try:
        error = response.json().get("error") or {}
        code = error.get("code") or error.get("type")
        param = error.get("param")

        # Only short machine identifiers, never the response message or raw request.
        def safe(s):
            import re

            return (
                s
                if isinstance(s, str)
                and re.fullmatch(r"[A-Za-z0-9._\[\]-]{1,80}", s)
                and not s.startswith("sk-")
                else ""
            )

        return safe(code), safe(param)
    except (ValueError, AttributeError):
        return "", ""


class Gateway:
    def __init__(self, store: Store, item, *, transport=None, dial=None):
        self.store = store
        self.job = item["id"]
        self.token = item["lease"]
        self.lean = (
            item["config"].get("memory") in (*LEAN_MODES, *GEOMETRY_MODES)
            and item["config"].get("route") == "compact"
            and item["mode"] == "initial"
        )
        self.probe_limits = {}
        self.client = httpx.Client(
            timeout=httpx.Timeout(480, connect=25, write=90, pool=15),
            transport=transport,
            follow_redirects=False,
            headers={
                "Authorization": "Bearer " + store.settings.credentials(),
                "Content-Type": "application/json",
            },
        )

        self.session = None
        if item["config"].get("transport") == "websocket":
            self.session = SheetSession(
                dial or (lambda: open_socket(self.client.headers["Authorization"]))
            )

    def close(self):
        if self.session:
            self.session.close()
        self.client.close()

    def _count(self, payload, *, probes=0):
        self.store.check_provider(self.job, self.token)
        data = json_bytes(payload)
        self._transfer("count", "http", payload, size=len(data), probes=probes)
        try:
            reply = self.client.post(ENDPOINT + "/input_tokens", content=data)
        except httpx.TransportError:
            self.store.pause_provider(self.job, self.token)
            raise Temporary("count_unavailable") from None
        if reply.status_code == 200:
            try:
                return reply.json()["input_tokens"]
            except (ValueError, KeyError, TypeError, RecursionError):
                raise ProviderFailure("Invalid token count. No inference started.") from None
        status = reply.status_code
        code, _ = _reason(reply)
        limited = status == 429 and code in RATE_CODES
        if limited or status in (408, 500, 502, 503, 504):
            delay = retry_after(reply.headers.get("retry-after"), time.time())
            self.store.pause_provider(self.job, self.token, delay or 0)
            if delay is not None:
                raise Temporary("rate_limit" if limited else "count_unavailable")
        elif status == 429 and code == "insufficient_quota":
            delay = retry_after(reply.headers.get("retry-after"), time.time())
            self.store.pause_provider(self.job, self.token, max(QUOTA_COOLDOWN, delay or 0))
            raise ProviderQuota
        raise ProviderFailure(f"Count endpoint HTTP {status} {code}".strip())

    def _transfer(self, kind, channel, payload, *, size, probes=0):
        parts = [
            part for msg in payload["input"] for part in msg.get("content", msg.get("output", []))
        ]
        self.store.trace(
            self.job,
            self.token,
            "transfer",
            {
                "phase": kind,
                "transport": channel,
                "images": sum(p["type"] == "input_image" for p in parts),
                "json_bytes": size,
                "shape_probes": probes,
                "continuation": "previous_response_id" in payload,
            },
        )

    def _full_count(self, step, body, content, max_tokens):
        # Only the preflight copies may change. The generation prompt and signature stay exact.
        counted = [{k: v for k, v in p.items() if k != "prompt_cache_breakpoint"} for p in content]
        count_request = dict(body, input=[body["input"][0], {"role": "user", "content": counted}])
        start = time.monotonic()
        probes = count_views(counted) if self.lean else 0
        n = self._count(count_request, probes=probes)
        if type(n) is not int or n <= 0:
            raise Limit("Invalid input token count")
        # This is an estimate, not an API guarantee. Reserve extra headroom in addition to
        # the normal high-price margin. Settle only against the actual usage receipt.
        allowance = n + max(512, math.ceil(n * 0.10)) if probes else n
        amount = preflight(allowance, max_tokens)
        if probes:
            self.probe_limits[step] = allowance
        self.store.trace(
            self.job,
            self.token,
            "counted",
            {
                "step": step,
                "input_tokens": n,
                "method": "shape_estimate" if probes else "exact",
                "input_allowance": allowance,
                "max_output_tokens": max_tokens,
                "seconds": round(time.monotonic() - start, 4),
                "explicit_breakpoints": sum("prompt_cache_breakpoint" in x for x in content),
            },
        )
        return amount

    def _prepare(self, step, body, content, max_tokens):
        session = self.session
        if session and session.parent and step.startswith("sheet.") and step.endswith((".0", ".1")):
            extra, allowance = session.parent.followup(body, repair=step.endswith(".1"))
            amount = preflight(allowance, max_tokens)
            self.store.trace(
                self.job,
                self.token,
                "continuation_budget",
                {
                    "step": step,
                    "input_allowance": allowance,
                    "max_output_tokens": max_tokens,
                },
            )
            return session, extra, amount

        amount = self._full_count(step, body, content, max_tokens)
        if session and step == "sheet.0.0":
            if session.open():
                return session, {}, amount
            self.store.trace(self.job, self.token, "http_fallback", {"reason": "handshake"})
        elif session and not step.startswith("survey."):
            # A checkpoint restores a proposal, never the connection that produced it.
            # Without a live parent even a validator repair needs a full independent prompt.
            session.close()
            self.store.trace(
                self.job, self.token, "http_fallback", {"reason": "independent_prompt"}
            )
        return None, {}, amount

    def _send(self, step, signature, request, amount, session):
        frame = {"type": "response.create", **request} if session else request
        payload = json_bytes(frame)
        ref = self.store.reserve(self.job, self.token, step, signature, amount)
        try:
            self._transfer("generate", "websocket" if session else "http", frame, size=len(payload))
        except Exception:
            # No send has been attempted.
            self.store.settle(ref, "refused", 0)
            raise
        try:
            if session:
                return session.exchange(payload), ref
            reply = self.client.post(
                ENDPOINT, content=payload, headers={"X-Client-Request-Id": ref}
            )
        except MissingParent:
            self.store.settle(ref, "refused", 0)
            raise
        except Throttled:
            self.store.settle(ref, "refused", 0, cooldown=0)
            raise Temporary("rate_limit") from None
        except QuotaRefused:
            self.store.settle(ref, "refused", 0, cooldown=QUOTA_COOLDOWN)
            raise ProviderQuota from None
        except Refused:
            self.store.settle(ref, "refused", 0)
            raise ProviderFailure("WebSocket request rejected before generation.") from None
        except (httpx.HTTPError, Unconfirmed):
            self.store.settle(ref, "unknown", cooldown=0)
            raise ProviderFailure(
                "Unconfirmed provider response. Reservation held. No automatic retry."
            ) from None
        if reply.status_code != 200:
            rejected = reply.status_code in (400, 401, 403, 404, 413, 422, 429)
            code, _ = _reason(reply)
            limited = reply.status_code == 429 and code in RATE_CODES
            delay = retry_after(reply.headers.get("retry-after"), time.time())
            quota = reply.status_code == 429 and code == "insufficient_quota"
            cooldown = None
            if limited or reply.status_code >= 500:
                cooldown = delay or 0
            elif quota:
                cooldown = max(QUOTA_COOLDOWN, delay or 0)
            self.store.settle(
                ref,
                "refused" if rejected else "unknown",
                0 if rejected else None,
                cooldown=cooldown,
            )
            if quota:
                raise ProviderQuota
            if limited and delay is not None:
                raise Temporary("rate_limit")
            raise ProviderFailure(
                f"Responses HTTP {reply.status_code} {' '.join(_reason(reply))}".strip()
            )
        try:
            obj = reply.json()
            if not isinstance(obj, dict):
                raise ValueError("Expected a Responses object")
            return obj, ref
        except (ValueError, RecursionError):
            self.store.settle(ref, "unknown")
            raise ProviderFailure("Invalid provider response. Reservation held.") from None

    def call(self, step, instructions, content, tools, max_tokens, *, allowed=None):
        declared = {t["name"] for t in tools}
        permitted = declared if allowed is None else set(allowed)
        if not permitted or not permitted <= declared:
            raise ProviderFailure("Invalid stage tool set")
        choice = (
            "required"
            if allowed is None
            else {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": tool} for tool in allowed],
            }
        )
        body = {
            "model": MODEL,
            "input": [
                {"role": "developer", "content": [text(instructions)]},
                {"role": "user", "content": content},
            ],
            "tools": tools,
            "tool_choice": choice,
            "parallel_tool_calls": False,
            "reasoning": {"effort": EFFORT},
        }
        # A grouped sheet grows by multiple batches and tool results. Retain its
        # source marker and let the cache boundary follow each eligible turn.
        # Short routes only pay for explicitly marked, reusable prefixes.
        grouped = step.startswith("sheet.") and "record_source_batch" in declared
        options = {"mode": "implicit" if grouped else "explicit", "ttl": "30m"}
        signature = fingerprint([body, max_tokens, options])
        try:
            cached = self.store.cached(self.job, step, signature)
        except InvalidCheckpoint:
            self.store.trace(self.job, self.token, "invalid_reused", {"step": step})
            raise UnusableToolOutput("Previous request unusable. Usage already recorded.") from None
        if cached is not None:
            if self.session and self.session.parent:
                self.session.close()
            self.store.trace(self.job, self.token, "checkpoint_reused", {"step": step})
            return cached
        if self.lean and step == "survey.0" and permitted == {"remember_map"}:
            memo = self.store.reuse_survey(self.job, self.token, signature)
            if memo is not None:
                return memo  # VisionAgent validates the schema and native bounds again.
        session, extra, amount = self._prepare(step, body, content, max_tokens)
        request = dict(
            body,
            store=False,
            service_tier="default",
            max_output_tokens=max_tokens,
            prompt_cache_options=options,
        )
        with TRACER.start_as_current_span(
            "chat " + MODEL, record_exception=False, set_status_on_exception=False
        ) as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", MODEL)
            span.set_attribute("gen_ai.provider.name", "openai")
            span.set_attribute("streetops.step", step)
            # Only an explicitly missing WebSocket parent allows an immediate HTTP fallback.
            for _ in range(2):
                try:
                    obj, ref = self._send(step, signature, request | extra, amount, session)
                except MissingParent:
                    if not session or not extra:
                        raise ProviderFailure("Unexpected missing response ID") from None
                    session.close()
                    self.store.trace(
                        self.job,
                        self.token,
                        "http_fallback",
                        {"reason": "previous_response_not_found"},
                    )
                    session, extra = None, {}
                    amount = self._full_count(step, body, content, max_tokens)
                    continue
                try:
                    if obj.get("service_tier") not in ("default", None) or not (
                        obj["model"] == MODEL or obj["model"].startswith(MODEL + "-")
                    ):
                        raise ValueError("Unexpected pricing")
                    raw = obj["usage"]
                    spent = cost(raw)
                    d = raw.get("input_tokens_details") or {}
                    usage = {
                        "input_tokens": raw["input_tokens"],
                        "output_tokens": raw["output_tokens"],
                        "cached_tokens": d.get("cached_tokens", 0),
                        "cache_write_tokens": d.get("cache_write_tokens", 0),
                        "cache_write_30m_tokens": (d.get("cache_write_tokens_details") or {}).get(
                            "ttl_30m_tokens", 0
                        ),
                        "model": obj["model"],
                        "effort": EFFORT,
                    }
                    # Keep missing detail distinct from a provider-reported zero. The total
                    # output is the billing field even on a truncated generation.
                    detail = raw.get("output_tokens_details")
                    reasoning = detail.get("reasoning_tokens") if isinstance(detail, dict) else None
                    if type(reasoning) is int and 0 <= reasoning <= raw["output_tokens"]:
                        usage["reasoning_tokens"] = reasoning
                    span.set_attribute("gen_ai.usage.input_tokens", raw["input_tokens"])
                    span.set_attribute("gen_ai.usage.output_tokens", raw["output_tokens"])
                except (ValueError, KeyError, AttributeError, TypeError):
                    self.store.settle(ref, "unknown")
                    raise ProviderFailure(
                        "Missing usage or unexpected tariff. Held reservation for reconciliation."
                    ) from None
                try:
                    calls = [x for x in obj["output"] if x["type"] == "function_call"]
                    if obj["status"] != "completed" or len(calls) != 1:
                        raise ValueError("Expected one completed tool call")
                    name = calls[0]["name"]
                    if name not in permitted:
                        raise ValueError("Tool outside stage")
                    result = {"name": name, "arguments": json.loads(calls[0]["arguments"])}
                    if not isinstance(result["arguments"], dict):
                        raise ValueError("Tool arguments must be an object")
                    fingerprint(result)
                except (ValueError, KeyError, TypeError, RecursionError):
                    if not self.store.settle(ref, "invalid", spent, usage):
                        raise ProviderFailure(
                            "Charge above reservation. Inference disabled."
                        ) from None
                    raise UnusableToolOutput(
                        "Incomplete response or disallowed tool. Usage recorded."
                    ) from None
                if not self.store.settle(ref, "done", spent, usage, result):
                    raise ProviderFailure(
                        "Charge exceeded preflight. Inference disabled for this ledger."
                    )
                if step in self.probe_limits and usage["input_tokens"] > self.probe_limits[step]:
                    self.store.trace(self.job, self.token, "count_drift", {"step": step})
                    raise ProviderFailure("Input exceeded shape allowance. Usage recorded.")
                self.store.check(self.job, self.token)
                if session:
                    session.parent = Parent.capture(
                        body, obj, calls[0], usage, repaired=step.endswith(".1")
                    )
                    if session.parent is None:
                        session.close()
                return result
        raise ProviderFailure("Continuation fallback exhausted")
