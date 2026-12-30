"""One failed Initial submission can be corrected without regenerating unchanged roads.

This opt-in study operates only after the original tool refuses a draft.
The caller must opt into copying the unlisted fields. Each edit is a whole field.
Revalidate the full, expanded proposal with the unmodified original tool.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

FIELDS = {
    "name",
    "polygon",
    "fixed_edges",
    "radius",
    "evidence",
    "continuation",
    "obstacles",
    "exits",
}
REQUIRED = {"roads", "exclusions", "unresolved"}
EDGE_ERROR = "fixed_edges indexes start at zero and must refer to polygon vertices"
HELP = (
    "Validation does not check map quality. Recheck the complete draft against the source, "
    "including roads not named in the error, both banks and junctions. Include all necessary "
    "geometry corrections. If uncertain, inspect details or send a full replacement. "
    "Correct the rejected draft with submit_roads. You can resubmit the complete inventory. "
    "Or, to keep EVERY unlisted road and field exactly, start the roads array with the "
    "provided keep object, followed by one object per changed road with its id and only "
    "the fields you change. Replace arrays in full. Include all aliases needed, exclusions "
    "and unresolved, in full as usual. When a polygon changes also give its fixed_edges. "
    "To add, rename or drop roads use a full submission. Verify edge indices from the "
    "actual banks and caps. Zero-based edge i runs from vertex i to the next vertex, "
    "including last to first. No coordinates or fixes will be guessed."
)


class RetryError(ValueError):
    pass


def _check(ok):
    if not ok:
        raise RetryError("Give a full submission or correct the explicit retry format.")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _dict(pairs):
    _check(len({k for k, _ in pairs}) == len(pairs))
    return dict(pairs)


def strict(raw):
    obj = json.loads(raw, object_pairs_hook=_dict)
    encode(obj)  # Reject non-finite numbers even in nested objects.
    return obj


def _roads(body):
    _check(type(body) is dict and REQUIRED <= body.keys() <= REQUIRED | {"aliases"})
    _check(all(type(body[key]) is list for key in REQUIRED) and body["roads"])
    aliases = body.get("aliases", {})
    _check(type(aliases) is dict and all(isinstance(t, str) for t in aliases.values()))
    by_id = {}
    for road in body["roads"]:
        _check(type(road) is dict and road.keys() <= FIELDS | {"id"})
        name = road.get("id")
        _check(isinstance(name, str) and name and name not in by_id)
        by_id[name] = road
    return by_id


def _bad_edges(roads):
    issues = []
    for key, road in roads.items():
        polygon = road.get("polygon")
        edges = road.get("fixed_edges", [])
        _check(type(polygon) is list and len(polygon) >= 3)
        _check(type(edges) is list and all(type(v) is int for v in edges))
        n = len(polygon)
        outside = {i for i in edges if i < 0 or i >= n}
        if not outside or (outside == {n} and 0 in edges and n - 1 in edges):
            continue  # Respect the existing explicitly supported closed-seam alias.
        issues.append({"id": key, "vertices": n, "invalid": sorted(outside)})
    return issues


@dataclass(frozen=True)
class Draft:
    payload: str
    token: str

    @property
    def marker(self):
        return {"keep_unlisted_from": self.token}

    @classmethod
    def after_error(cls, call_id, raw, error):
        message = error.strip()
        if message != EDGE_ERROR and not re.fullmatch(
            r"missing road IDs \[.*\]; supply roads or aliases", message
        ):
            return None
        try:
            body = strict(raw)
            issues = _bad_edges(_roads(body))
            if message == EDGE_ERROR and not issues:
                return None
        except (TypeError, ValueError):
            return None
        token = sha256(encode([call_id, body]).encode()).hexdigest()[:16]
        return cls(raw, token)

    def feedback(self, error):
        facts = _bad_edges(_roads(strict(self.payload)))
        return encode({"error": error, "invalid_edges": facts, "keep": self.marker, "retry": HELP})

    def expand(self, edit):
        _check(type(edit) is dict and REQUIRED <= edit.keys() <= REQUIRED | {"aliases"})
        _check(type(edit["roads"]) is list and len(edit["roads"]) >= 1)
        _check(edit["roads"][0] == self.marker)
        original = strict(self.payload)
        valid = _roads(original)
        changed = set()
        for patch in edit["roads"][1:]:
            _check(type(patch) is dict and {"id"} < patch.keys() <= FIELDS | {"id"})
            name = patch["id"]
            _check(type(name) is str and name in valid and name not in changed)
            _check("polygon" not in patch or "fixed_edges" in patch)
            valid[name].update(deepcopy(patch))
            changed.add(name)
        result = {**deepcopy(edit), "roads": original["roads"]}
        _roads(result)
        _check(result != strict(self.payload))
        return result


def is_edit(body):
    items = body.get("roads", []) if isinstance(body, dict) else []
    return isinstance(items, list) and any(
        isinstance(r, dict) and "keep_unlisted_from" in r for r in items
    )


def install(runner):
    """A fresh closure per case. There is no global or cross-sheet memory."""
    previous = runner.execute_tool_call
    pending = None
    journal = []

    def tool(call, sequence):
        nonlocal pending
        if call["name"] != "submit_roads":
            return previous(call, sequence)
        try:
            params = strict(call["arguments"])
            partial = is_edit(params)
            if partial:
                _check(pending is not None)
                params = pending.expand(params)
                call = {**call, "arguments": encode(params)}
        except (TypeError, ValueError):
            pending = None
            return {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": encode(
                    {"error": "Invalid retry or JSON. Send the full original inventory."}
                ),
            }
        pending = None
        result = previous(call, sequence)
        parsed = json.loads(result["output"])
        error = parsed.get("error")
        if isinstance(error, str):
            pending = Draft.after_error(call["call_id"], call["arguments"], error)
            if pending is not None:
                result = {**result, "output": pending.feedback(error)}
        journal.append(
            {
                "step": sequence,
                "partial": partial,
                "expanded": params,
                "accepted": "mask_sha256" in parsed,
            }
        )
        runner.save(runner.CASE / "submit_journal.json", journal)
        return result

    runner.execute_tool_call = tool
