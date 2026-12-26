"""Compare image transport and output contract offline, holding the model proposals fixed."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.a03.agent import VisionAgent
from streetops.artifacts import verify
from streetops.config import Settings, default_data, workflow_version
from streetops.masks import load_mask
from streetops.store import Store


class Transport:
    """Never calls an external service. Only reuses validated proposal data."""

    def __init__(self, archive):
        self.archive = archive
        self.stats = {"calls": 0, "image_occurrences": 0, "image_pixels": 0, "jpeg_bytes": 0}

    def call(self, step, instructions, content, tools, max_tokens, *, allowed=None):
        self.stats["calls"] += 1
        for part in content:
            if part["type"] == "input_image":
                raw = base64.b64decode(part["image_url"].split(",", 1)[-1], validate=True)
                with Image.open(io.BytesIO(raw)) as im:
                    self.stats["image_pixels"] += im.width * im.height
                self.stats["image_occurrences"] += 1
                self.stats["jpeg_bytes"] += len(raw)
        if step.startswith("sheet."):
            observations = [
                n
                for k, t in self.archive.items()
                if k.startswith("read.")
                for n in t["arguments"]["observations"]
            ]
            plan = next(
                t["arguments"] for t in self.archive.values() if t["name"] == "submit_roads"
            )
            return {
                "name": "record_sheet",
                "arguments": {"observations": observations, "plan": plan},
            }
        return self.archive[step]


def run(store, trial):
    with store.connection() as con:
        job = con.execute(
            "SELECT id FROM jobs WHERE actor='pilot' AND idem=?", (trial,)
        ).fetchone()[0]
        raw = con.execute(
            "SELECT step,result FROM calls WHERE job=? AND state='done' ORDER BY started", (job,)
        ).fetchall()
    responses = {r[0]: json.loads(r[1]) for r in raw}
    if len(responses) != 5 or sum(t["name"] == "submit_roads" for t in responses.values()) != 1:
        raise ValueError("Expected the fixed first staged pilot trace")
    output = {
        "from": trial,
        "workflow": workflow_version(),
        "paid_requests": 0,
        "claim": "Image transfer, tool validation and render parity only. Same frozen proposals. The compact simulation assumes no extra detail request.",
    }
    path = verify(store, job, store.revision(job, 1))
    reference = load_mask(path / "mask.png")
    with Image.open(path / "source.png") as image:
        for route in ("staged", "compact"):
            transport = Transport(responses)
            events = []
            agent = VisionAgent(
                image, transport, lambda *e, sink=events: sink.append(e), lambda: None
            )
            inv, mask, alerts, roads, _ = agent.run("initial", route)
            if any(e[0] == "tool_rejected" for e in events):
                raise ValueError("Invalid proposal")
            output[route] = transport.stats | {
                "tiles": len(inv["tiles"]),
                "roads": len(roads),
                "mask_diff_px": int(np.count_nonzero(reference != (mask > 0))),
                "exit_flags": [x["description"] for x in alerts if x["kind"] == "exit"],
            }
    if any(output[r]["mask_diff_px"] or output[r]["tiles"] != 12 for r in ("staged", "compact")):
        raise ValueError("Reconstruction mismatch")
    output["image_pixel_reduction"] = (
        1 - output["compact"]["image_pixels"] / output["staged"]["image_pixels"]
    )
    output["transport_reduction"] = (
        1 - output["compact"]["jpeg_bytes"] / output["staged"]["jpeg_bytes"]
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-trial", default="ny2-a01")
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = run(Store(Settings(a.data)), a.from_trial)
    body = json.dumps(result, indent=2) + "\n"
    if a.out:
        a.out.write_text(body)
    print(body)
