"""Input staging, versioned artifacts and verified delivery."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import uuid
import warnings
import zipfile

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import EFFORT, MAX_INVENTORY, MAX_UPLOAD, MODEL, ROOT, workflow_version
from .contracts import Correction, Decision, load_inventory, tiles
from .masks import (
    decode_labelme,
    digest,
    json_bytes,
    labelme,
    load_mask,
    validate_size,
)
from .render import apply_strokes, overlay
from .store import Conflict, Store

EXAMPLE = ROOT / "example"
DEMO_SOURCE = "752bd08117fd657ddb1ad24713595e5ed374f5033377dd055b33ee132ffe69d8"
DEMO_PLAN = "78c8f3a4921081f8d7fbd222b6b5757c21e1aba2a1b5e3c15c475cdcf10521f4"
RAW_TYPES = ("JPEG", "PNG", "TIFF", "JPEG2000")
PUBLIC_FILES = {"mask.png", "overlay.jpg", "preview.jpg", "preview-mask.png", "source.png"}
MANDATORY = PUBLIC_FILES | {"labelme.json", "inventory.json", "review.json"}


def check_space(path, needed):
    if shutil.disk_usage(path).free < needed + 256 * 1024 * 1024:
        raise ValueError("Insufficient local disk space")


def inspect_input(file):
    try:
        with Image.open(file, formats=RAW_TYPES) as im:
            validate_size(*im.size)
            frames = getattr(im, "n_frames", 1)
            if frames != 1:
                if im.format != "TIFF" or frames > 9 or im.tag_v2.get(254, 0) != 0:
                    raise ValueError("Provide one primary, full-resolution scan")
                base = im.size
                for frame in range(1, frames):
                    im.seek(frame)
                    if im.tag_v2.get(254) != 1 or im.width >= base[0] or im.height >= base[1]:
                        raise ValueError(
                            "Additional TIFF frames must be tagged reduced-size previews"
                        )
                im.seek(0)
            if im.getexif().get(274, 1) != 1:
                raise ValueError("Provide a single upright raster without an orientation transform")
            if im.mode not in ("L", "1", "RGB", "P", "RGBA", "CMYK"):
                raise ValueError("Provide an 8-bit scan")
            if im.mode == "RGBA" or "transparency" in im.info:
                raise ValueError("Flatten transparent scans onto white before submission")
            return im.size, im.format
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError("Unsupported or damaged scan") from e


def geo_info(path):
    """Read affine metadata from the supplied GeoTIFF only. No network or sidecars."""
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    with (
        rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO", PROJ_NETWORK="OFF"
        ),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, driver="GTiff") as src:
            if not src.crs:
                if src.gcps[0] or src.rpcs or not src.transform.is_identity:
                    raise ValueError("Reproject to an affine GeoTIFF with a declared CRS first")
                return None
            if (
                src.transform.is_identity
                or src.transform.is_degenerate
                or not np.all(np.isfinite(tuple(src.transform)))
            ):
                raise ValueError("Missing or invalid affine transform")
            return {
                "crs": src.crs.to_wkt(),
                "transform": list(src.transform)[:6],
                "area_or_point": src.tags().get("AREA_OR_POINT", "Area"),
            }


def write_geotiff(path, mask, geo):
    import rasterio
    from rasterio.transform import Affine

    transform = Affine(*geo["transform"])
    with rasterio.Env(PROJ_NETWORK="OFF", GDAL_PAM_ENABLED="NO"):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=1,
            width=mask.shape[1],
            height=mask.shape[0],
            dtype="uint8",
            crs=geo["crs"],
            transform=transform,
            compress="DEFLATE",
            tiled=True,
        ) as dst:
            dst.write(mask, 1)
            dst.update_tags(AREA_OR_POINT=geo["area_or_point"])
        with rasterio.open(path, driver="GTiff") as src:
            if (
                src.crs != rasterio.crs.CRS.from_wkt(geo["crs"])
                or src.transform != transform
                or not np.array_equal(src.read(1), mask)
            ):
                raise ValueError("GeoTIFF round trip failed")


def stage_upload(stream, path):
    count = 0
    with path.open("xb") as dst:
        while part := stream.read(1024 * 1024):
            count += len(part)
            if count > MAX_UPLOAD:
                raise ValueError("Scan exceeds upload limit")
            dst.write(part)
    return count


def submit(store: Store, stream, name, mode, actor, idem, *, replay=None, cap=None, confirm=False):
    if mode not in ("replay", "initial", "max"):
        raise ValueError("Invalid mode")
    name = name.strip()
    if not name or len(name) > 128 or any(ord(c) < 32 for c in name):
        raise ValueError("Give the sheet a name (1–128 printable characters)")
    if mode != "replay" and (not confirm or not store.settings.live or replay is not None):
        raise Conflict("Explicit live authorization is required, without prior geometry")
    if mode == "replay" and not replay:
        raise ValueError("Replay needs a source-bound inventory")
    cap = 0 if mode == "replay" else (cap if cap is not None else store.settings.job_cap)
    if mode != "replay" and not 0 < cap <= store.settings.job_cap:
        raise ValueError("Invalid job budget")
    key = uuid.uuid4().hex
    folder = store.cases / key
    check_space(store.cases, MAX_UPLOAD)
    folder.mkdir(mode=0o700)
    try:
        path = folder / "input"
        stage_upload(stream, path)
        size, fmt = inspect_input(path)
        sha = digest(path)
        config = {
            "workflow": workflow_version(),
            "format": fmt,
            "surface": bool(mode == "initial" and store.settings.surface),
            "geo": geo_info(path) if fmt == "TIFF" else None,
            "model": MODEL if mode != "replay" else None,
            "route": (
                "replay"
                if mode == "replay"
                else "compact"
                if mode == "initial" and store.settings.compact and len(tiles(*size)) <= 12
                else "staged"
            ),
        }
        if mode != "replay":
            config["effort"] = EFFORT
            config["street_policy"] = store.settings.street_policy
        if mode == "initial" and (store.settings.source_first or store.settings.survey_geometry):
            config.update(
                route="source_v21" if store.settings.survey_geometry else "source_v2",
                transport=store.settings.transport,
                street_policy="evidence",
                surface=False,
            )
        if config["route"] == "compact":
            config["transport"] = store.settings.transport
            config["trim_overlap"] = store.settings.trim_overlap
            if store.settings.guard != "off":
                config["guard"] = store.settings.guard
            config["memory"] = "off" if store.settings.memory == "review" else store.settings.memory
        if replay is not None:
            if len(replay) > MAX_INVENTORY:
                raise ValueError("Replay inventory exceeds size limit")
            try:
                envelope = json.loads(replay)
                if (
                    set(envelope) != {"source_sha256", "inventory"}
                    or envelope["source_sha256"] != sha
                ):
                    raise ValueError("Replay does not match the uploaded source hash")
                valid = load_inventory(envelope["inventory"], size)
            except (KeyError, TypeError, AttributeError, RecursionError) as e:
                raise ValueError("Malformed replay inventory") from e
            (folder / "replay.json").write_bytes(json_bytes(valid))
            config["inventory_sha256"] = digest(folder / "replay.json")
        result = store.submit(key, name, mode, actor, sha, size, config, cap, idem)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if result != key:
        shutil.rmtree(folder)
    return result


def submit_self_review(store, parent, actor, idem, *, cap, confirm=False):
    """Create an independent paid task bound to one verified, unedited initial proposal."""
    if not confirm or not store.settings.live:
        raise Conflict("Self-review requires live mode and explicit payment confirmation")
    if type(cap) is not int or not 0 < cap <= store.settings.job_cap:
        raise ValueError("Invalid self-review budget")
    old = store.job(parent)
    if old["mode"] != "initial" or old["revision"] != 1 or old["state"] != "review":
        raise Conflict("Choose an unedited Initial draft in review")
    if len(tiles(old["width"], old["height"])) > 12:
        raise ValueError("Visual self-review supports up to 12 source tiles")
    record = store.revision(parent, 1)
    if record["meta"]["source_sha256"] != old["source"]:
        raise Conflict("Source mismatch")
    # Input is the immutable version, never a path provided by the operator.
    config = dict(
        workflow=workflow_version(),
        route="self_review",
        street_policy=old["config"].get("street_policy", "solid"),
        memory="review" if store.settings.memory == "review" else "off",
        model=MODEL,
        effort=EFFORT,
        transport="http",
        format=old["config"]["format"],
        geo=old["config"]["geo"],
        surface=old["config"].get("surface", False),
        parent=parent,
        parent_manifest=record["manifest"],
        parent_mask=record["mask"],
    )
    key = uuid.uuid4().hex
    folder = store.cases / key
    check_space(store.cases, MAX_UPLOAD)
    folder.mkdir(mode=0o700)
    try:
        shutil.copyfile(store.cases / parent / "input", folder / "input")
        if digest(folder / "input") != old["source"]:
            raise Conflict("Changed source scan")
        result = store.submit(
            key,
            old["name"][:112] + " · Self-review",
            "self_review",
            actor,
            old["source"],
            (old["width"], old["height"]),
            config,
            cap,
            idem,
        )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if result != key:
        shutil.rmtree(folder)
    return result


def load_parent(store, item):
    cfg = item["config"]
    parent = cfg["parent"]
    record = store.revision(parent, 1)
    if (
        record["manifest"] != cfg["parent_manifest"]
        or record["mask"] != cfg["parent_mask"]
        or record["meta"]["source_sha256"] != item["source"]
    ):
        raise Conflict("Parent version mismatch")
    folder = verify(store, parent, record)
    size = (item["width"], item["height"])
    inv = load_inventory(json.loads((folder / "inventory.json").read_bytes()), size)
    mask = load_mask(folder / "mask.png").astype(np.uint8) * 255
    if mask.shape != size[::-1]:
        raise Conflict("Parent mask dimensions changed")
    return inv, mask


def example(store, actor, idem):
    if digest(EXAMPLE / "inventory.json") != DEMO_PLAN:
        raise ValueError("Example inventory changed")
    replay = json_bytes(
        {
            "source_sha256": DEMO_SOURCE,
            "inventory": json.loads((EXAMPLE / "inventory.json").read_bytes()),
        }
    )
    with (EXAMPLE / "camden.jpg").open("rb") as stream:
        return submit(store, stream, "Camden · 1885 · 16", "replay", actor, idem, replay=replay)


def read_scan(store, item):
    root = store.cases / item["id"]
    if digest(root / "input") != item["source"]:
        raise ValueError("Source integrity failure")
    if item["config"]["workflow"] != workflow_version():
        raise ValueError("Workflow changed. Submit a new job or resume under the pinned version.")
    with Image.open(root / "input", formats=RAW_TYPES) as im:
        if im.size != (item["width"], item["height"]):
            raise ValueError("Source size mismatch")
        return im.convert("RGB")


def source_png(image, path):
    # Drop all EXIF, profiles and external metadata from the normalized raster.
    clean = Image.fromarray(np.asarray(image))
    clean.save(path, "PNG", compress_level=2)


def build_revision(
    store,
    item,
    image,
    mask,
    inventory,
    alerts,
    roads,
    *,
    token=None,
    actor="worker",
    qa=None,
    edits=None,
    previous=None,
    center=None,
    surface=None,
):
    job = item["id"]
    if mask.dtype != np.uint8 or mask.shape != (image.height, image.width):
        raise ValueError("Expected an aligned uint8 mask")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError("Non-binary street mask")
    check_space(store.root, mask.size * 5)
    root = store.cases / job
    folder = "v" + uuid.uuid4().hex
    target = root / folder
    target.mkdir(mode=0o700)
    try:
        if previous is None:
            source_png(image, target / "source.png")
        else:
            # A revision has its own immutable directory and shares an immutable scan.
            os.link(previous / "source.png", target / "source.png")
        if center is not None:
            if (
                not surface
                or surface["fallback"]
                or np.count_nonzero(center != mask) != surface["removed_px"]
                or np.any(mask > center)
            ):
                raise ValueError("Invalid inner-bank comparison")
            Image.fromarray(center).save(target / "ink-center.png")
        imask = Image.fromarray(mask)
        imask.save(target / "mask.png")
        (target / "labelme.json").write_bytes(json_bytes(labelme(mask)))
        if not np.array_equal(load_mask(target / "labelme.json"), mask > 0):
            raise ValueError("LabelMe round-trip mismatch")
        preview = image.copy()
        preview.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        preview.save(target / "preview.jpg", "JPEG", quality=91)
        imask.resize(preview.size, Image.Resampling.NEAREST).save(target / "preview-mask.png")
        del preview
        overlay(image, mask).save(target / "overlay.jpg", "JPEG", quality=92)
        if geo := item["config"]["geo"]:
            write_geotiff(target / "mask.tif", mask, geo)
        tagged = [a | {"id": f"v{item['revision'] + 1}-{i}"} for i, a in enumerate(alerts, 1)]
        meta = {
            "alerts": tagged,
            "roads": roads,
            "tiles": len(tiles(*image.size)),
            "street_pixels": int(np.count_nonzero(mask)),
            "mask_sha256": digest(target / "mask.png"),
            "geo": bool(geo),
            "source_sha256": item["source"],
            "model": item["config"]["model"],
            "route": item["config"].get("route", item["mode"]),
            "mode": item["mode"],
            "size_wh": list(image.size),
            "geometry_role": "pre-edit proposal" if previous else "agent proposal",
            "review_origin": "human_edit" if previous else item["mode"],
            "boundary_info": surface,
            "has_ink_center": center is not None,
        }
        for key in ("memory", "street_policy", "trim_overlap", "guard"):
            if key in item["config"]:
                meta[key] = item["config"][key]
        if item["mode"] == "self_review":
            meta["parent_job"] = item["config"]["parent"]
            meta["parent_mask_sha256"] = item["config"]["parent_mask"]
            if qa:
                meta["self_review"] = dict(
                    findings=len(qa["inspection"]["findings"]),
                    proposals=len(qa["patches"]),
                    accepted=sum(d["keep"] for d in qa["decisions"]),
                    added_px=qa["added_px"],
                    removed_px=qa["removed_px"],
                )
        (target / "inventory.json").write_bytes(json_bytes(inventory))
        (target / "review.json").write_bytes(
            json_bytes({"candidate": meta, "visual_qa": qa, "edits": edits})
        )
        files = {p.name: digest(p) for p in target.iterdir()}
        manifest = {
            "format": "streetops/v1",
            "job": job,
            "revision": item["revision"] + 1,
            "source_sha256": item["source"],
            "workflow": item["config"]["workflow"],
            "mode": item["mode"],
            "geo": geo,
            "has_ink_center": center is not None,
            "size_wh": list(image.size),
            "files": files,
        }
        (target / "manifest.json").write_bytes(json_bytes(manifest))
        # The transaction is the publication pointer. Incomplete folders cannot become visible.
        return store.record_revision(
            job,
            actor,
            item["revision"],
            folder,
            meta,
            digest(target / "manifest.json"),
            token=token,
            edits={k: v for k, v in (edits or {}).items() if k != "strokes"},
        )
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


def verify(store, job, record, filename=None):
    root = store.cases / job / record["folder"]
    try:
        if digest(root / "manifest.json") != record["manifest"]:
            raise Conflict("Manifest has changed")
        data = json.loads((root / "manifest.json").read_bytes())
        expected = MANDATORY | ({"mask.tif"} if data["geo"] else set())
        if data.get("has_ink_center"):
            expected = expected | {"ink-center.png"}
        if (
            data["job"] != job
            or data["revision"] != record["rev"]
            or set(data["files"]) != expected
            or data["files"]["mask.png"] != record["mask"]
        ):
            raise Conflict("Manifest not bound to this candidate")
        if filename and filename not in PUBLIC_FILES | (
            {"ink-center.png"} if data.get("has_ink_center") else set()
        ):
            raise KeyError("Unknown artifact")
        for name in [filename] if filename else expected:
            if digest(root / name) != data["files"][name]:
                raise Conflict("Artifact integrity failure")
    except OSError as exc:
        raise Conflict("Candidate files unavailable") from exc
    return root


def correct(store, job, actor, change: Correction):
    item = store.job(job)
    record = store.revision(job)
    if (
        item["state"] != "review"
        or record["rev"] != change.revision
        or record["mask"] != change.mask_sha256
    ):
        raise Conflict("Cannot edit a stale candidate")
    folder = verify(store, job, record)
    mask = load_mask(folder / "mask.png").astype(np.uint8) * 255
    if change.use_ink_center:
        if not record["meta"].get("has_ink_center"):
            raise Conflict("No ink-center alternative exists for this draft")
        edited = (
            load_mask(verify(store, job, record, "ink-center.png") / "ink-center.png").astype(
                np.uint8
            )
            * 255
        )
    else:
        edited = apply_strokes(mask, change.strokes)
    initial = store.revision(job, 1)
    original = load_mask(verify(store, job, initial, "mask.png") / "mask.png")
    union = int(np.count_nonzero(original | (edited > 0)))
    edits = {
        "prior_mask": record["mask"],
        "initial_mask": initial["mask"],
        "reason": change.reason,
        "operation": "ink_center" if change.use_ink_center else "brush",
        "strokes": [x.model_dump() for x in change.strokes],
        "added": int(np.count_nonzero(edited > mask)),
        "removed": int(np.count_nonzero(mask > edited)),
        "changed_vs_initial": int(np.count_nonzero(original != (edited > 0))),
        "union_with_initial": union,
    }
    alerts = [
        a
        for a in record["meta"]["alerts"]
        if a["kind"] not in ("edited", "empty", "extent", "boundary")
    ]
    alerts.append({"kind": "edited", "description": change.reason, "box": None})
    if not edited.any():
        alerts.append(
            {"kind": "empty", "description": "No street pixels after edits.", "box": None}
        )
    if np.count_nonzero(edited) > edited.size * 0.65:
        alerts.append(
            {"kind": "extent", "description": "Over 65% street pixels after edits.", "box": None}
        )
    with Image.open(folder / "source.png") as image:
        return build_revision(
            store,
            item,
            image,
            edited,
            json.loads((folder / "inventory.json").read_bytes()),
            alerts,
            record["meta"]["roads"],
            actor=actor,
            previous=folder,
            edits=edits,
            qa={"inherited_from": 1, "applies_to_current_pixels": False},
        )


def decide(store, job, actor, decision: Decision):
    record = store.revision(job)
    verify(store, job, record)
    return store.decide(job, actor, decision)


def deliver(store, job):
    decision = store.decision(job)
    if not decision or decision["action"] != "approve":
        raise Conflict("Review and approval required")
    record = store.revision(job)
    root = verify(store, job, record)
    if decision["manifest_sha256"] != record["manifest"] or decision["revision"] != record["rev"]:
        raise Conflict("Approval is not for this revision")
    output = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024)
    try:
        with zipfile.ZipFile(output, "w", zipfile.ZIP_STORED) as z:
            for name in [
                "manifest.json",
                *sorted(json.loads((root / "manifest.json").read_bytes())["files"]),
            ]:
                z.write(root / name, name)
            z.writestr("acceptance.json", json_bytes(decision))
        output.seek(0)
        return output
    except BaseException:
        output.close()
        raise


def verify_bundle(stream):
    """Verify a local release without extracting user-controlled archive members."""
    import hashlib

    with zipfile.ZipFile(stream) as z:
        infos = z.infolist()
        if len(infos) > 12 or sum(s.file_size for s in infos) > 900 * 1024**2:
            raise ValueError("Oversized bundle")
        if any(
            s.file_size > 4 * 1024**2
            for s in infos
            if s.filename in ("manifest.json", "acceptance.json")
        ):
            raise ValueError("Metadata too large")
        manifest = z.read("manifest.json")
        doc = json.loads(manifest)
        approval = json.loads(z.read("acceptance.json"))
        expected = MANDATORY | ({"mask.tif"} if doc["geo"] else set())
        if doc.get("has_ink_center"):
            expected = expected | {"ink-center.png"}
        if (
            set(doc["files"]) != expected
            or len(infos) != len(expected) + 2
            or set(z.namelist()) != expected | {"manifest.json", "acceptance.json"}
            or approval["action"] != "approve"
            or approval["revision"] != doc["revision"]
            or approval["mask_sha256"] != doc["files"]["mask.png"]
            or hashlib.sha256(manifest).hexdigest() != approval["manifest_sha256"]
        ):
            raise ValueError("Inconsistent approval or bundle membership")
        for name, sha in doc["files"].items():
            with z.open(name) as entry:
                if hashlib.file_digest(entry, "sha256").hexdigest() != sha:
                    raise ValueError("Bad artifact hash: " + name)
        mask = decode_labelme(json.loads(z.read("labelme.json")))
        with Image.open(io.BytesIO(z.read("mask.png")), formats=("PNG",)) as im:
            if list(im.size) != doc["size_wh"] or not np.array_equal(
                mask.astype(np.uint8) * 255, np.asarray(im)
            ):
                raise ValueError("Mask does not match native LabelMe pixels")
        return {
            "job": doc["job"],
            "revision": doc["revision"],
            "files": len(expected),
            "manifest_sha256": approval["manifest_sha256"],
        }
