"""Use visual context to adjudicate native, bounded counterfactual edits."""

from dataclasses import asdict, dataclass
from itertools import islice
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .config import ROOT
from .contracts import Model, function_tool
from .masks import fingerprint
from .provider import UnusableToolOutput, pixels, text
from .render import padded_box
from .stencil import PolygonEdit, _overlaps, _window, apply, cells, seams
from .store import Limit

SLOTS = 6


@dataclass(frozen=True)
class Option:
    edit: PolygonEdit
    exclusion: int | None = None


class Vote(Model):
    target: int = Field(ge=1, le=SLOTS)
    verdict: Literal["street", "building", "keep", "uncertain"]
    fact: str = Field(min_length=1, max_length=280)


class Votes(Model):
    votes: list[Vote] = Field(min_length=1, max_length=SLOTS)


def crossings(before, mask, cuts, check):
    """Localize a contradiction where a negative stroke clips through a road."""
    if not before:
        return
    for i, ring in enumerate(cuts):
        check()
        x, y, w, h = cv2.boundingRect(ring)
        if w * h > 5_000_000 or x < 0 or y < 0 or x + w > mask.shape[1] or y + h > mask.shape[0]:
            continue
        roi = np.s_[y : y + h, x : x + w]
        area = np.zeros((h, w), np.uint8)
        origin = np.int32([x, y])
        cv2.fillPoly(area, [ring - origin], 255)
        area &= before[0][roi] & ~mask[roi]
        contours = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for p in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            if not 1000 <= cv2.contourArea(p) <= 250_000:
                continue
            poly = cv2.approxPolyDP(p, 1.5, True).reshape(-1, 2)
            points = (poly + origin).tolist()
            win = _window(points, mask.shape)
            if not win:
                continue
            region, origin2 = win
            footprint = np.zeros_like(mask[region])
            cv2.fillPoly(footprint, [np.int32(points) - origin2], 255)
            if cv2.countNonZero(footprint & ~before[0][region]) > 0.03 * cv2.countNonZero(
                footprint
            ):
                continue
            # At least two separate original approaches touch the disputed area.
            edge = cv2.dilate(footprint, np.ones((9, 9), np.uint8)) & mask[region] & ~footprint
            stats = cv2.connectedComponentsWithStats(edge, connectivity=8)[2]
            if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 100) >= 2:
                yield Option(PolygonEdit("add", "cross_cut", points), i)


def approaches(mask, suggestions, cuts):
    """Offer two supported banks with one mouth, even if the other end is uncertain."""
    for q in suggestions:
        if (
            q["barrier"]
            or q["support"] < 0.80
            or q["face"] < 0.35
            or q["tint"] > 0.05
            or q["length"] < 2.5 * q["width"]
            or not cv2.isContourConvex(np.int32(q["banks"]))
        ):
            continue
        win = _window(q["banks"], mask.shape)
        if not win:
            continue
        roi, origin = win
        local = mask[roi]
        fill = np.zeros_like(local)
        cv2.fillPoly(fill, [np.int32(q["banks"]) - origin], 255)
        if cv2.countNonZero(fill & local) > 0.15 * cv2.countNonZero(fill):
            continue
        blocked = [i for i, r in enumerate(cuts) if _overlaps(fill, origin, [r])]
        if len(blocked) <= 1:
            yield Option(
                PolygonEdit("add", "approach", q["banks"]), blocked[0] if blocked else None
            )


def _symbol(edit):
    # Compact, nearly round isolated marks are poor building hypotheses.
    points = np.int32(edit.polygon)
    (_, _), radius = cv2.minEnclosingCircle(points)
    return radius < 80 and cv2.contourArea(cv2.convexHull(points)) > 0.78 * np.pi * radius**2


def propose(image, mask, cuts, before, suggestions, check):
    adds = [*crossings(before, mask, cuts, check), *approaches(mask, suggestions, cuts)]
    remove = [Option(e) for e in cells(image, mask, check) if not _symbol(e)]
    return (adds[:3] + remove[:3] + adds[3:] + remove[3:])[:SLOTS]


def views(image, mask, options):
    yield text(dict(targets=len(options)))
    for n, option in enumerate(options, 1):
        p = option.edit
        ring = np.int32(p.polygon)
        _, _, w, h = cv2.boundingRect(ring)
        box = padded_box(p.polygon, image.size, max(270, min(780, max(w, h))))
        x, y, u, v = box
        scan = image.crop(box).convert("RGB")
        scan.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        yield from pixels(scan, dict(target=n, operation=p.action, view="original"))
        preview = scan.copy()
        preview.thumbnail((600, 600))
        road = mask[y:v, x:u]
        change = np.zeros_like(road)
        cv2.fillPoly(change, [ring - np.int32([x, y])], 255)
        adding = p.action == "add"
        change &= ~road if adding else road
        for field, tint, alpha in [
            (road, (7, 100, 250), 95),
            (change, (252, 107, 0) if adding else (228, 12, 132), 175),
        ]:
            matte = Image.fromarray(field).resize(preview.size, Image.Resampling.BOX)
            preview.paste(tint, mask=matte.point(lambda v, a=alpha: v * a / 255))
        yield from pixels(preview, dict(target=n, view="registered proposal"))


def review(agent, mask, options):
    """Only candidate IDs cross the tool boundary. An invalid vote cannot move a vertex."""
    if not options:
        return []
    tool, step = "decide_polygons", "repair.0"
    args = [function_tool(tool, Votes, "Vote on every proposed street or building correction.")]
    agent.check()
    guide = (ROOT / "policy" / "adjudicate.txt").read_text().strip()
    try:
        answer = agent.gateway.call(
            step, guide, list(views(agent.source, mask, options)), args, 1536
        )
    except (Limit, UnusableToolOutput) as exc:
        verdict = "budget" if isinstance(exc, Limit) else "invalid"
    else:
        agent.log("proposal", dict(step=step, tool=tool))
        try:
            if answer["name"] != tool:
                raise ValueError("Unexpected review tool")
            votes = sorted(Votes.model_validate(answer["arguments"]).votes, key=lambda v: v.target)
            if [v.target for v in votes] != list(range(1, len(options) + 1)):
                raise ValueError("Expected exactly one vote per polygon")
            for v, q in zip(votes, options, strict=True):
                if (v.verdict == "street" and q.edit.action != "add") or (
                    v.verdict == "building" and q.edit.action != "remove"
                ):
                    raise ValueError("Vote does not match proposed action")
        except (KeyError, ValueError):
            agent.log("tool_rejected", dict(step=step, category="polygon"))
            verdict = "invalid"
        else:
            agent.log(
                "tool_valid",
                dict(step=step, tool=tool, input_sha256=fingerprint(answer["arguments"])),
            )
            return [v.model_dump() for v in votes]
    return [dict(target=i + 1, verdict=verdict, fact="") for i in range(len(options))]


def inspect(agent, mask, inventory, cuts, before, suggestions):
    if not mask.any():
        return mask, [], []
    roads = inventory["roads"]
    edits = list(islice(seams(agent.source, mask, roads), 6))
    options = propose(agent.source, mask, cuts, before, suggestions, agent.check)
    votes = review(agent, mask, options)
    decisions = []
    overrides = {}
    for option, v in zip(options, votes, strict=True):
        decisions.append({**asdict(option), **v})
        if v["verdict"] in {"street", "building"}:
            if option.exclusion is not None:
                overrides[len(edits)] = option.exclusion
            edits.append(option.edit)
    result, actions = apply(mask, edits, roads, cuts, agent.check, overrides=overrides)
    return result, actions, decisions
