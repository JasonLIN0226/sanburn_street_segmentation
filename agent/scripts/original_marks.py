"""Optional wire representation for Initial, with each edge flag at its own start.

Only the last source-batch ACK changes before submission. Never infer a flag,
delete a vertex, recover an invalid index, or alter the renderer.
"""

from __future__ import annotations

import json
from copy import deepcopy

ACK = "All tile notes saved. Inspect any needed native detail, then submit roads."
NOTE = (
    "For each road in submit_roads prefer trace instead of polygon and fixed_edges. "
    "trace lists the same native perimeter in order. Use [x,y] for ordinary vertices "
    "or [x,y,1] to keep the OUTGOING edge straight from this vertex to the next. "
    "The last goes to the first. This places each fixed edge on its actual start "
    "without counting indices. Do not mix formats on a road. The original format "
    "is still allowed. Keep all other fields, exclusions and evidence as usual."
)


def expand(body):
    """Convert only explicit traces. The normal inventory validator still runs."""
    result = deepcopy(body)
    for road in result["roads"]:
        if "trace" not in road:
            continue
        if "polygon" in road or "fixed_edges" in road:
            raise ValueError("Use trace or polygon with fixed_edges, never both.")
        vertices = road.pop("trace")
        if not isinstance(vertices, list) or len(vertices) < 3:
            raise ValueError("A trace needs at least three vertices.")
        polygon, edges = [], []
        for i, p in enumerate(vertices):
            if (
                not isinstance(p, list)
                or len(p) not in (2, 3)
                or any(type(v) is not int for v in p)
                or p[2:] not in ([], [1])
            ):
                raise ValueError("Each trace vertex must be [x,y] or [x,y,1] in native pixels.")
            polygon.append(p[:2])
            if len(p) == 3:
                edges.append(i)
        road.update(polygon=polygon, fixed_edges=edges)
    return result


def install(runner):
    """Attach to one fresh Initial runner after setup and before the first call."""
    previous = runner.execute_tool_call

    def tool(call, sequence):
        if call["name"] == "submit_roads":
            try:
                doc = json.loads(call["arguments"])
                if any("trace" in road for road in doc["roads"]):
                    call = {**call, "arguments": json.dumps(expand(doc), allow_nan=False)}
            except (TypeError, KeyError, ValueError) as error:
                return {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps(
                        {"error": str(error), "retry": "Give the full inventory."}
                    ),
                }
        result = previous(call, sequence)
        if call["name"] == "record_source_batch" and isinstance(result["output"], str):
            ack = json.loads(result["output"])
            if ack == {"message": ACK}:
                result = {**result, "output": json.dumps({"message": ACK + " " + NOTE})}
        return result

    runner.execute_tool_call = tool
