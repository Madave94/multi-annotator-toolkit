"""Lossless COCO backup (`mat-export`) and restore/merge (`mat-import`) with `mat-project`."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any

import fiftyone as fo

from multi_annotator_toolkit.io_coco import (
    _coco_poly_to_fo_points,
    _extract_entity_id,
    _extract_entity_list,
)
from multi_annotator_toolkit.jobs import (
    JOBS_INFO_KEY,
    SCREENING_COMPLETED_FIELD,
    SCREENING_SCHEMA_INFO_KEY,
    SESSIONS_INFO_KEY,
    get_review_reasons,
    get_screening_schema,
    is_sample_completed_for_job,
    set_review_reasons,
    set_screening_schema,
    validate_review_reasons,
    validate_screening_schema,
)
from multi_annotator_toolkit.project import CLASS_COLORS_INFO_KEY, validate_class_colors
from multi_annotator_toolkit.schema import (
    ALL_STATUSES,
    ASSIGNED_ENTITIES_FIELD,
    ENTITY_LIST_FIELD,
    ENTITY_SESSIONS_FIELD,
    REVIEWS_FIELD,
    SCREENING_FIELD,
    ensure_dataset_schema,
    ensure_entity_field,
    entity_field_name,
    get_entity_fields,
    get_or_create_dataset,
    sanitize_identifier,
)

VALID_CONFLICT_POLICIES = ("fail", "overwrite", "skip", "keep-both")


def export_project_coco(
    dataset: fo.Dataset,
    output_path: str | Path,
    *,
    verified_only: bool = False,
    use_rater_keys: bool = False,
) -> Path:
    """Export the full dataset to a COCO-compatible JSON with `mat-project` alongside `images` and `annotations`.

    Stores the complete `project.yaml` schema (`dataset`, `classes`, `screening_schema`,
    `entity_types`, `jobs`) under top-level `"mat-project"` so the export serves both as
    a standard multi-entity COCO dataset and a full lossless backup.
    """
    ensure_dataset_schema(dataset)
    dataset.compute_metadata()

    entity_fields = get_entity_fields(dataset)
    entity_types = {
        meta["entity_id"]: meta.get("entity_type", "human")
        for meta in entity_fields.values()
    }
    img_list_key = "rater_list" if use_rater_keys else "entity_list"
    ann_id_key = "rater_id" if use_rater_keys else "entity_id"

    cat_name_to_id: dict[str, int] = {
        name: i for i, name in enumerate(dataset.default_classes or [], start=1)
    }

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    next_ann_id = 1

    all_fps = dataset.values("filepath")
    common_root = (
        Path(os.path.commonpath([str(Path(fp).resolve().parent) for fp in all_fps]))
        if all_fps
        else None
    )

    for idx, sample in enumerate(dataset, start=1):
        if sample.metadata is None or not sample.metadata.width or not sample.metadata.height:
            raise ValueError(f"Sample {sample.id} is missing image width/height metadata.")
        width = float(sample.metadata.width)
        height = float(sample.metadata.height)
        img_id = (
            int(sample["coco_image_id"])
            if sample.has_field("coco_image_id") and sample["coco_image_id"] is not None
            else idx
        )

        esessions = dict(sample[ENTITY_SESSIONS_FIELD] or {})
        elist = list(sample[ENTITY_LIST_FIELD] or [])
        screening_done = (
            list(sample[SCREENING_COMPLETED_FIELD] or [])
            if sample.has_field(SCREENING_COMPLETED_FIELD)
            else []
        )
        rel_name = (
            Path(sample.filepath).resolve().relative_to(common_root).as_posix()
            if common_root is not None
            else Path(sample.filepath).name
        )
        images.append(
            {
                "id": img_id,
                "file_name": rel_name,
                "width": int(width),
                "height": int(height),
                img_list_key: esessions if esessions else elist,
                "assigned_entities": list(sample[ASSIGNED_ENTITIES_FIELD] or []),
                "screening": dict(sample[SCREENING_FIELD] or {}),
                "screening_completed_entities": screening_done,
                "reviews": dict(sample[REVIEWS_FIELD] or {}) if sample.has_field(REVIEWS_FIELD) else {},
                "tags": list(sample.tags or []),
            }
        )

        for field_name, meta in entity_fields.items():
            task = meta["task"]
            eid = meta["entity_id"]
            sid = meta["session_id"]
            container = sample[field_name]
            if container is None:
                continue

            if task == "bbox":
                for det in container.detections:
                    status = det.get_attribute_value("status", "human")
                    if verified_only and status == "auto_unverified":
                        continue
                    cat_id = cat_name_to_id.setdefault(det.label, len(cat_name_to_id) + 1)
                    x, y, w, h = det.bounding_box
                    px, py, pw, ph = x * width, y * height, w * width, h * height
                    ann: dict[str, Any] = {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "task": "bbox",
                        "bbox": [round(px, 2), round(py, 2), round(pw, 2), round(ph, 2)],
                        "area": round(pw * ph, 2),
                        "iscrowd": 0,
                        ann_id_key: eid,
                        "status": status,
                    }
                    if sid is not None:
                        ann["session_id"] = sid
                    if det.confidence is not None:
                        ann["confidence"] = float(det.confidence)
                    if det.get_attribute_value("model_name", None) is not None:
                        ann["model_name"] = det.get_attribute_value("model_name")
                    annotations.append(ann)
                    next_ann_id += 1
            else:
                for pl in container.polylines:
                    status = pl.get_attribute_value("status", "human")
                    if verified_only and status == "auto_unverified":
                        continue
                    cat_id = cat_name_to_id.setdefault(pl.label, len(cat_name_to_id) + 1)
                    segm: list[list[float]] = []
                    xs: list[float] = []
                    ys: list[float] = []
                    for ring in pl.points:
                        flat: list[float] = []
                        for rx, ry in ring:
                            px, py = float(rx) * width, float(ry) * height
                            flat.extend([round(px, 2), round(py, 2)])
                            xs.append(px)
                            ys.append(py)
                        segm.append(flat)
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    bw, bh = max_x - min_x, max_y - min_y
                    ann = {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "task": "segm",
                        "bbox": [round(min_x, 2), round(min_y, 2), round(bw, 2), round(bh, 2)],
                        "segmentation": segm,
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                        ann_id_key: eid,
                        "status": status,
                    }
                    if sid is not None:
                        ann["session_id"] = sid
                    if pl.confidence is not None:
                        ann["confidence"] = float(pl.confidence)
                    if pl.get_attribute_value("model_name", None) is not None:
                        ann["model_name"] = pl.get_attribute_value("model_name")
                    annotations.append(ann)
                    next_ann_id += 1

    categories = [
        {"id": cid, "name": name}
        for name, cid in sorted(cat_name_to_id.items(), key=lambda kv: kv[1])
    ]
    payload = {
        "mat-project": {
            "version": "0.6.2",
            "dataset": dataset.name,
            "classes": list(dataset.default_classes or []),
            "class_colors": dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {}),
            "screening_schema": get_screening_schema(dataset),
            "review_reasons": get_review_reasons(dataset),
            "entity_types": entity_types,
            "sessions": dict(dataset.info.get(SESSIONS_INFO_KEY) or {}),
            "jobs": dict(dataset.info.get(JOBS_INFO_KEY) or {}),
        },
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def build_job_export_payload(
    dataset: fo.Dataset,
    job_id: str,
    *,
    completed_only: bool = False,
) -> dict[str, Any]:
    """Build a job-scoped COCO + `mat-project` export dict (JSON only, no images).

    Scoped strictly to the job's images, task type, assigned entities, session, and reviews.
    When `completed_only=True`, exports only `(image, entity)` entries marked complete for this job
    (and omits images with zero completed entries).
    """
    ensure_dataset_schema(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY) or {})
    job = jobs.get(job_id)
    if job is None:
        raise KeyError(f"Job {job_id!r} not found.")

    view = dataset.match_tags(job["job_tag"])
    if len(view) > 0:
        view.compute_metadata()

    job_task = job["task_type"]
    job_entities = list(job.get("entity_ids") or [])
    job_ent_set = set(job_entities)
    job_sess = job.get("session_id")
    rev_prefix = f"{sanitize_identifier(job_id)}:"

    all_fields = get_entity_fields(dataset)
    scoped_fields = {
        fname: meta
        for fname, meta in all_fields.items()
        if job_task in ("bbox", "segm")
        and meta["task"] == job_task
        and meta["entity_id"] in job_ent_set
        and meta["session_id"] == job_sess
    }
    entity_types = {
        meta["entity_id"]: meta.get("entity_type", "human")
        for meta in scoped_fields.values()
    }

    job_classes = list(job.get("classes") or dataset.default_classes or [])
    cat_name_to_id: dict[str, int] = {
        name: i for i, name in enumerate(job_classes, start=1)
    }

    all_fps = view.values("filepath")
    common_root = (
        Path(os.path.commonpath([os.path.dirname(fp) for fp in all_fps]))
        if all_fps
        else None
    )

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    next_ann_id = 1

    for idx, sample in enumerate(view, start=1):
        done_eids = [eid for eid in job_entities if is_sample_completed_for_job(sample, job, eid)]
        if completed_only and not done_eids:
            continue
        allowed_eids = set(done_eids) if completed_only else job_ent_set

        if sample.metadata is None or not sample.metadata.width or not sample.metadata.height:
            raise ValueError(f"Sample {sample.id} is missing image width/height metadata.")
        width = float(sample.metadata.width)
        height = float(sample.metadata.height)
        img_id = (
            int(sample["coco_image_id"])
            if sample.has_field("coco_image_id") and sample["coco_image_id"] is not None
            else idx
        )

        rel_name = (
            Path(sample.filepath).relative_to(common_root).as_posix()
            if common_root is not None
            else Path(sample.filepath).name
        )

        if job_task == "screening":
            raw_scr = sample[SCREENING_FIELD] or {}
            scr_out = {
                eid: dict(val)
                for eid, val in raw_scr.items()
                if eid in allowed_eids and isinstance(val, dict)
            }
            scr_done_out = done_eids
            ent_list_out: Any = []
        else:
            scr_out = {}
            scr_done_out = []
            ent_list_out = (
                {eid: [job_sess] for eid in done_eids} if job_sess else done_eids
            )

        raw_revs = dict(sample[REVIEWS_FIELD] or {}) if sample.has_field(REVIEWS_FIELD) else {}
        revs_out = {
            k: v
            for k, v in raw_revs.items()
            if k.startswith(rev_prefix) and k[len(rev_prefix):] in allowed_eids
        }

        images.append(
            {
                "id": img_id,
                "file_name": rel_name,
                "width": int(width),
                "height": int(height),
                "entity_list": ent_list_out,
                "assigned_entities": list(job_entities),
                "screening": scr_out,
                "screening_completed_entities": scr_done_out,
                "reviews": revs_out,
                "tags": [t for t in (sample.tags or []) if not t.startswith("job:") or t == job["job_tag"]],
            }
        )

        for field_name, meta in scoped_fields.items():
            eid = meta["entity_id"]
            if eid not in allowed_eids:
                continue
            container = sample[field_name]
            if container is None:
                continue

            if job_task == "bbox":
                for det in container.detections:
                    status = det.get_attribute_value("status", "human")
                    cat_id = cat_name_to_id.setdefault(det.label, len(cat_name_to_id) + 1)
                    x, y, w, h = det.bounding_box
                    px, py, pw, ph = x * width, y * height, w * width, h * height
                    ann: dict[str, Any] = {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "task": "bbox",
                        "bbox": [round(px, 2), round(py, 2), round(pw, 2), round(ph, 2)],
                        "area": round(pw * ph, 2),
                        "iscrowd": 0,
                        "entity_id": eid,
                        "status": status,
                    }
                    if job_sess is not None:
                        ann["session_id"] = job_sess
                    if det.confidence is not None:
                        ann["confidence"] = float(det.confidence)
                    if det.get_attribute_value("model_name", None) is not None:
                        ann["model_name"] = det.get_attribute_value("model_name")
                    annotations.append(ann)
                    next_ann_id += 1
            else:
                for pl in container.polylines:
                    status = pl.get_attribute_value("status", "human")
                    cat_id = cat_name_to_id.setdefault(pl.label, len(cat_name_to_id) + 1)
                    segm: list[list[float]] = []
                    xs: list[float] = []
                    ys: list[float] = []
                    for ring in pl.points:
                        flat: list[float] = []
                        for rx, ry in ring:
                            px, py = float(rx) * width, float(ry) * height
                            flat.extend([round(px, 2), round(py, 2)])
                            xs.append(px)
                            ys.append(py)
                        segm.append(flat)
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    bw, bh = max_x - min_x, max_y - min_y
                    ann = {
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "task": "segm",
                        "bbox": [round(min_x, 2), round(min_y, 2), round(bw, 2), round(bh, 2)],
                        "segmentation": segm,
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                        "entity_id": eid,
                        "status": status,
                    }
                    if job_sess is not None:
                        ann["session_id"] = job_sess
                    if pl.confidence is not None:
                        ann["confidence"] = float(pl.confidence)
                    if pl.get_attribute_value("model_name", None) is not None:
                        ann["model_name"] = pl.get_attribute_value("model_name")
                    annotations.append(ann)
                    next_ann_id += 1

    categories = [
        {"id": cid, "name": name}
        for name, cid in sorted(cat_name_to_id.items(), key=lambda kv: kv[1])
    ]
    all_sessions = dict(dataset.info.get(SESSIONS_INFO_KEY) or {})
    scoped_sessions = {job_sess: all_sessions[job_sess]} if job_sess and job_sess in all_sessions else {}
    return {
        "mat-project": {
            "version": "0.6.2",
            "dataset": dataset.name,
            "classes": job_classes,
            "class_colors": dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {}),
            "screening_schema": job.get("screening_schema") or get_screening_schema(dataset),
            "review_reasons": get_review_reasons(dataset),
            "entity_types": entity_types,
            "sessions": scoped_sessions,
            "jobs": {job_id: dict(job)},
            "export_scope": {
                "job_id": job_id,
                "completed_only": bool(completed_only),
            },
        },
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def _canonical_detections(
    dets: list[fo.Detection], width: float, height: float
) -> list[tuple]:
    """Canonical pixel-rounded signature for order-independent bbox equality checks."""
    sig: list[tuple] = []
    for d in dets:
        x, y, w, h = d.bounding_box
        sig.append(
            (
                str(d.label),
                (
                    round(float(x) * width, 2),
                    round(float(y) * height, 2),
                    round(float(w) * width, 2),
                    round(float(h) * height, 2),
                ),
                str(d.get_attribute_value("status", "human")),
                d.get_attribute_value("model_name", None),
                round(float(d.confidence), 4) if d.confidence is not None else None,
            )
        )
    return sorted(sig, key=str)


def _canonical_polylines(
    polys: list[fo.Polyline], width: float, height: float
) -> list[tuple]:
    """Canonical pixel-rounded signature for order-independent polygon equality checks."""
    sig: list[tuple] = []
    for p in polys:
        rings = tuple(
            tuple(
                (round(float(rx) * width, 2), round(float(ry) * height, 2))
                for rx, ry in ring
            )
            for ring in p.points
        )
        sig.append(
            (
                str(p.label),
                rings,
                str(p.get_attribute_value("status", "human")),
                p.get_attribute_value("model_name", None),
                round(float(p.confidence), 4) if p.confidence is not None else None,
            )
        )
    return sorted(sig, key=str)


def _build_fo_labels(
    task: str,
    raw_anns: list[dict[str, Any]],
    cat_id_to_name: dict[int, str],
    width: float,
    height: float,
    eid: str,
    sid: str | None,
) -> fo.Detections | fo.Polylines:
    """Convert raw `mat-export` annotation dicts into a FiftyOne label container."""
    if task == "bbox":
        dets: list[fo.Detection] = []
        for ann in raw_anns:
            status = ann.get("status", "human")
            if status not in ALL_STATUSES:
                raise ValueError(f"Invalid annotation status {status!r}")
            x, y, w, h = ann["bbox"]
            dets.append(
                fo.Detection(
                    label=cat_id_to_name[int(ann["category_id"])],
                    bounding_box=[
                        float(x) / width,
                        float(y) / height,
                        float(w) / width,
                        float(h) / height,
                    ],
                    confidence=(
                        float(ann["confidence"])
                        if ann.get("confidence") is not None
                        else None
                    ),
                    status=status,
                    model_name=ann.get("model_name"),
                    entity_id=eid,
                    session_id=sid,
                )
            )
        return fo.Detections(detections=dets)

    polys: list[fo.Polyline] = []
    for ann in raw_anns:
        status = ann.get("status", "human")
        if status not in ALL_STATUSES:
            raise ValueError(f"Invalid annotation status {status!r}")
        rings = _coco_poly_to_fo_points(ann["segmentation"], width, height)
        polys.append(
            fo.Polyline(
                label=cat_id_to_name[int(ann["category_id"])],
                points=rings,
                closed=True,
                filled=True,
                confidence=(
                    float(ann["confidence"])
                    if ann.get("confidence") is not None
                    else None
                ),
                status=status,
                model_name=ann.get("model_name"),
                entity_id=eid,
                session_id=sid,
            )
        )
    return fo.Polylines(polylines=polys)


def _merge_entity_meta(
    sample: fo.Sample,
    add_entities: list[str],
    add_sessions: dict[str, list[str]],
    add_assigned: list[str],
    add_screening_done: list[str],
    add_tags: list[str],
) -> None:
    """Union additive sample-level metadata (entity_list, sessions, assigned, tags)."""
    elist = list(sample[ENTITY_LIST_FIELD] or [])
    for eid in add_entities:
        if eid not in elist:
            elist.append(eid)
    sample[ENTITY_LIST_FIELD] = elist

    esessions = {k: list(v) for k, v in (sample[ENTITY_SESSIONS_FIELD] or {}).items()}
    for eid, sids in add_sessions.items():
        cur = esessions.setdefault(eid, [])
        for sid in sids:
            if sid not in cur:
                cur.append(sid)
        if eid not in elist:
            elist.append(eid)
    sample[ENTITY_LIST_FIELD] = elist
    sample[ENTITY_SESSIONS_FIELD] = esessions

    assigned = list(sample[ASSIGNED_ENTITIES_FIELD] or [])
    for eid in add_assigned:
        if eid not in assigned:
            assigned.append(eid)
    sample[ASSIGNED_ENTITIES_FIELD] = assigned

    if add_screening_done:
        tdone = (
            list(sample[SCREENING_COMPLETED_FIELD] or [])
            if sample.has_field(SCREENING_COMPLETED_FIELD)
            else []
        )
        for eid in add_screening_done:
            if eid not in tdone:
                tdone.append(eid)
        sample[SCREENING_COMPLETED_FIELD] = tdone

    if add_tags:
        cur_tags = list(sample.tags or [])
        for t in add_tags:
            if t not in cur_tags:
                cur_tags.append(t)
        sample.tags = cur_tags


def import_project_coco(
    dataset_name: str,
    input_path: str | Path,
    images_dir: str | Path,
    *,
    on_conflict: str = "fail",
    rename_suffix: str | None = None,
    dry_run: bool = False,
    persistent: bool = True,
) -> dict[str, Any]:
    """Restore or merge a `mat-export` JSON (with `mat-project`) into a FiftyOne dataset.

    - If `dataset_name` does not exist, creates it fresh with the embedded project schema.
    - If `dataset_name` exists, merges per `(image file_name, task, entity_id, session_id)`
      and per `(image file_name, screening[entity_id])`:
        - Missing entries are added.
        - Identical entries are skipped silently (shared-ancestor safe).
        - Diverged entries are handled by `on_conflict`:
          * `"fail"` (default): raise `ValueError` before modifying the database.
          * `"overwrite"`: incoming replaces existing on conflicts.
          * `"skip"`: existing is kept on conflicts.
          * `"keep-both"`: existing is kept and conflicting incoming annotations are
            imported under `<entity_id>_<rename_suffix>`.
    """
    if on_conflict not in VALID_CONFLICT_POLICIES:
        raise ValueError(
            f"Invalid on_conflict={on_conflict!r}; expected one of {VALID_CONFLICT_POLICIES}."
        )
    clean_suffix = (rename_suffix or "").strip()
    if on_conflict == "keep-both" and not clean_suffix:
        raise ValueError(
            "--rename-suffix is required when on_conflict='keep-both'."
        )

    input_file = Path(input_path).resolve()
    img_root = Path(images_dir).resolve()
    if not input_file.is_file():
        raise FileNotFoundError(f"Input JSON file not found: {input_file}")
    if not img_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_root}")

    payload = json.loads(input_file.read_text(encoding="utf-8"))
    if "mat-project" not in payload:
        raise ValueError(
            "Input JSON is missing top-level 'mat-project' section. "
            "Use mat-load-coco for plain multi-entity COCO files."
        )
    for key in ("images", "annotations", "categories"):
        if key not in payload:
            raise ValueError(f"Input JSON is missing required key {key!r}.")

    proj = payload["mat-project"]
    inc_classes = list(proj.get("classes") or [])
    inc_class_colors = (
        validate_class_colors(proj["class_colors"])
        if proj.get("class_colors") is not None
        else {}
    )
    inc_screening_schema = (
        validate_screening_schema(proj["screening_schema"])
        if proj.get("screening_schema") is not None
        else []
    )
    inc_review_reasons = (
        validate_review_reasons(proj["review_reasons"])
        if proj.get("review_reasons") is not None
        else None
    )
    inc_entity_types: dict[str, str] = dict(proj.get("entity_types") or {})
    inc_sessions: dict[str, Any] = dict(proj.get("sessions") or {})
    inc_jobs: dict[str, Any] = dict(proj.get("jobs") or {})

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in payload["categories"]}
    image_map = {int(img["id"]): img for img in payload["images"]}

    anns_by_img: dict[int, dict[tuple[str, str, str | None], list[dict[str, Any]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    for ann in payload["annotations"]:
        img_id = int(ann["image_id"])
        if img_id not in image_map:
            continue
        eid = _extract_entity_id(ann)
        sid = str(ann["session_id"]) if ann.get("session_id") is not None else None
        task = str(
            ann.get("task")
            or ("segm" if ann.get("segmentation") else "bbox")
        )
        anns_by_img[img_id][(task, eid, sid)].append(ann)

    is_fresh = not fo.dataset_exists(dataset_name)
    existing_ds: fo.Dataset | None = None
    existing_by_fname: dict[str, fo.Sample] = {}

    if not is_fresh:
        existing_ds = fo.load_dataset(dataset_name)
        ensure_dataset_schema(existing_ds)
        cur_schema_by_key = {
            f["key"]: f for f in get_screening_schema(existing_ds)
        }
        for spec in inc_screening_schema:
            old_spec = cur_schema_by_key.get(spec["key"])
            if old_spec and old_spec["type"] != spec["type"]:
                raise ValueError(
                    f"Screening schema type conflict for key {spec['key']!r}: "
                    f"existing={old_spec['type']!r} vs incoming={spec['type']!r}."
                )
        ex_fps = existing_ds.values("filepath")
        ex_root = (
            Path(os.path.commonpath([str(Path(fp).resolve().parent) for fp in ex_fps]))
            if ex_fps
            else None
        )
        for sample in existing_ds:
            rel_key = (
                Path(sample.filepath).resolve().relative_to(ex_root).as_posix()
                if ex_root is not None
                else Path(sample.filepath).name
            )
            existing_by_fname[rel_key] = sample
            existing_by_fname.setdefault(Path(sample.filepath).name, sample)

    # --- Phase 1: Diff & plan (read-only) ---
    conflicts: list[dict[str, Any]] = []
    added_images = 0
    added_entity_fields = 0
    unchanged_skipped = 0
    overwritten_fields = 0
    kept_both_fields = 0
    skipped_conflicts = 0

    new_image_plans: list[dict[str, Any]] = []
    update_plans: list[dict[str, Any]] = []

    for img_id, img_info in image_map.items():
        fname = str(img_info["file_name"])
        width = float(img_info["width"])
        height = float(img_info["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions ({width}x{height}) for image {fname!r}")

        elist, esessions = _extract_entity_list(img_info)
        inc_assigned = [str(e) for e in (img_info.get("assigned_entities") or elist)]
        inc_screening = dict(img_info.get("screening") or {})
        inc_screening_done = [str(e) for e in (img_info.get("screening_completed_entities") or [])]
        inc_reviews = {
            str(k): dict(v)
            for k, v in (img_info.get("reviews") or {}).items()
            if isinstance(v, dict)
        }
        inc_tags = [str(t) for t in (img_info.get("tags") or [])]
        img_anns = anns_by_img.get(img_id, {})

        existing_sample = existing_by_fname.get(fname)
        if existing_sample is None:
            filepath = (img_root / fname).resolve()
            if not filepath.is_file():
                raise FileNotFoundError(f"Image file not found for new sample: {filepath}")
            added_images += 1
            added_entity_fields += len(img_anns)
            new_image_plans.append(
                {
                    "img_id": img_id,
                    "filepath": str(filepath),
                    "width": width,
                    "height": height,
                    "elist": elist,
                    "esessions": esessions,
                    "assigned": inc_assigned,
                    "screening": inc_screening,
                    "screening_done": inc_screening_done,
                    "reviews": inc_reviews,
                    "tags": inc_tags,
                    "anns": img_anns,
                }
            )
            continue

        field_writes: list[tuple[str, str, str | None, fo.Detections | fo.Polylines]] = []
        extra_entities: list[str] = list(elist)
        extra_sessions: dict[str, list[str]] = {k: list(v) for k, v in esessions.items()}
        extra_assigned: list[str] = list(inc_assigned)
        extra_screening_done: list[str] = list(inc_screening_done)

        cur_screening = {
            k: dict(v)
            for k, v in (existing_sample[SCREENING_FIELD] or {}).items()
            if isinstance(v, dict)
        }
        screening_updates: dict[str, dict[str, Any]] = {}
        for eid, inc_vals in inc_screening.items():
            if not isinstance(inc_vals, dict) or not inc_vals:
                continue
            cur_vals = cur_screening.get(eid)
            if cur_vals is None:
                screening_updates[eid] = dict(inc_vals)
                added_entity_fields += 1
            elif cur_vals == inc_vals:
                unchanged_skipped += 1
            else:
                conflicts.append(
                    {
                        "file_name": fname,
                        "task": "screening",
                        "entity_id": eid,
                        "existing": cur_vals,
                        "incoming": inc_vals,
                    }
                )
                if on_conflict == "overwrite":
                    screening_updates[eid] = dict(inc_vals)
                    overwritten_fields += 1
                elif on_conflict == "skip":
                    skipped_conflicts += 1
                elif on_conflict == "keep-both":
                    new_eid = f"{eid}_{clean_suffix}"
                    screening_updates[new_eid] = dict(inc_vals)
                    if new_eid not in extra_screening_done:
                        extra_screening_done.append(new_eid)
                    kept_both_fields += 1

        for (task, eid, sid), raw_anns in img_anns.items():
            field_name = entity_field_name(task, eid, sid)
            inc_container = _build_fo_labels(
                task, raw_anns, cat_id_to_name, width, height, eid, sid
            )
            cur_container = (
                existing_sample[field_name]
                if existing_sample.has_field(field_name)
                else None
            )

            if cur_container is None:
                field_writes.append((task, eid, sid, inc_container))
                added_entity_fields += 1
                continue

            if task == "bbox":
                same = _canonical_detections(
                    cur_container.detections, width, height
                ) == _canonical_detections(inc_container.detections, width, height)
                ex_cnt = len(cur_container.detections)
                in_cnt = len(inc_container.detections)
            else:
                same = _canonical_polylines(
                    cur_container.polylines, width, height
                ) == _canonical_polylines(inc_container.polylines, width, height)
                ex_cnt = len(cur_container.polylines)
                in_cnt = len(inc_container.polylines)

            if same:
                unchanged_skipped += 1
                continue

            conflicts.append(
                {
                    "file_name": fname,
                    "task": task,
                    "entity_id": eid,
                    "session_id": sid,
                    "existing_count": ex_cnt,
                    "incoming_count": in_cnt,
                }
            )
            if on_conflict == "overwrite":
                field_writes.append((task, eid, sid, inc_container))
                overwritten_fields += 1
            elif on_conflict == "skip":
                skipped_conflicts += 1
            elif on_conflict == "keep-both":
                new_eid = f"{eid}_{clean_suffix}"
                renamed_container = _build_fo_labels(
                    task, raw_anns, cat_id_to_name, width, height, new_eid, sid
                )
                inc_entity_types.setdefault(
                    new_eid, inc_entity_types.get(eid, "human")
                )
                field_writes.append((task, new_eid, sid, renamed_container))
                if new_eid not in extra_entities:
                    extra_entities.append(new_eid)
                if new_eid not in extra_assigned:
                    extra_assigned.append(new_eid)
                if sid is not None:
                    extra_sessions.setdefault(new_eid, [])
                    if sid not in extra_sessions[new_eid]:
                        extra_sessions[new_eid].append(sid)
                kept_both_fields += 1

        cur_reviews = {
            str(k): dict(v)
            for k, v in (
                (existing_sample[REVIEWS_FIELD] or {})
                if existing_sample.has_field(REVIEWS_FIELD)
                else {}
            ).items()
            if isinstance(v, dict)
        }
        review_updates: dict[str, dict[str, Any]] = {}
        for rkey, inc_rec in inc_reviews.items():
            cur_rec = cur_reviews.get(rkey)
            if cur_rec is None:
                review_updates[rkey] = dict(inc_rec)
                added_entity_fields += 1
            elif cur_rec == inc_rec:
                unchanged_skipped += 1
            else:
                conflicts.append(
                    {
                        "file_name": fname,
                        "task": "review",
                        "entity_id": rkey,
                        "existing": cur_rec,
                        "incoming": inc_rec,
                    }
                )
                if on_conflict == "overwrite":
                    review_updates[rkey] = dict(inc_rec)
                    overwritten_fields += 1
                elif on_conflict == "skip":
                    skipped_conflicts += 1
                elif on_conflict == "keep-both":
                    new_rkey = f"{rkey}_{clean_suffix}"
                    review_updates[new_rkey] = dict(inc_rec)
                    kept_both_fields += 1

        update_plans.append(
            {
                "sample": existing_sample,
                "field_writes": field_writes,
                "screening_updates": screening_updates,
                "review_updates": review_updates,
                "extra_entities": extra_entities,
                "extra_sessions": extra_sessions,
                "extra_assigned": extra_assigned,
                "screening_done": extra_screening_done,
                "tags": inc_tags,
            }
        )

    summary = {
        "dataset": dataset_name,
        "mode": "restore" if is_fresh else "merge",
        "dry_run": dry_run,
        "on_conflict": on_conflict,
        "added_images": added_images,
        "added_entity_fields": added_entity_fields,
        "unchanged_skipped": unchanged_skipped,
        "overwritten_fields": overwritten_fields,
        "kept_both_fields": kept_both_fields,
        "skipped_conflicts": skipped_conflicts,
        "conflicts": conflicts,
    }

    if dry_run:
        return summary

    if conflicts and on_conflict == "fail":
        lines = [
            f"Import aborted due to {len(conflicts)} conflict(s) (on_conflict='fail'):"
        ]
        for c in conflicts[:20]:
            if c["task"] in ("screening", "review"):
                lines.append(
                    f"  - {c['file_name']} [{c['task']}] entity={c['entity_id']} "
                    f"existing={c['existing']!r} vs incoming={c['incoming']!r}"
                )
            else:
                sess = f" session={c['session_id']}" if c.get("session_id") else ""
                lines.append(
                    f"  - {c['file_name']} [{c['task']}] entity={c['entity_id']}{sess} "
                    f"(existing={c['existing_count']} vs incoming={c['incoming_count']})"
                )
        if len(conflicts) > 20:
            lines.append(f"  ... and {len(conflicts) - 20} more.")
        lines.append(
            "Re-run with --on-conflict overwrite | skip | keep-both --rename-suffix <tag>."
        )
        raise ValueError("\n".join(lines))

    # --- Phase 2: Apply writes ---
    dataset = (
        get_or_create_dataset(dataset_name, persistent=persistent)
        if is_fresh
        else existing_ds
    )
    assert dataset is not None
    ensure_dataset_schema(dataset)
    if not dataset.has_sample_field(SCREENING_COMPLETED_FIELD):
        dataset.add_sample_field(
            SCREENING_COMPLETED_FIELD, fo.ListField, subfield=fo.StringField
        )

    merged_classes = list(
        dict.fromkeys(list(dataset.default_classes or []) + inc_classes)
    )
    dataset.default_classes = merged_classes
    if inc_class_colors:
        merged_colors = dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {})
        for k, v in inc_class_colors.items():
            merged_colors.setdefault(k, v)
        dataset.info[CLASS_COLORS_INFO_KEY] = merged_colors

    cur_schema = list(dataset.info.get(SCREENING_SCHEMA_INFO_KEY) or [])
    cur_keys = {f["key"] for f in cur_schema}
    for spec in inc_screening_schema:
        if spec["key"] not in cur_keys:
            cur_schema.append(spec)
            cur_keys.add(spec["key"])
    if cur_schema:
        set_screening_schema(dataset, cur_schema)

    if inc_review_reasons is not None:
        if is_fresh or on_conflict == "overwrite":
            set_review_reasons(dataset, inc_review_reasons)
        else:
            cur_rr = get_review_reasons(dataset)
            merged_rr = {
                "instance": list(dict.fromkeys(cur_rr["instance"] + inc_review_reasons["instance"])),
                "image": list(dict.fromkeys(cur_rr["image"] + inc_review_reasons["image"])),
            }
            set_review_reasons(dataset, merged_rr)

    sessions = dict(dataset.info.get(SESSIONS_INFO_KEY) or {})
    for sid_k, sspec in inc_sessions.items():
        if sid_k not in sessions or on_conflict == "overwrite":
            sessions[sid_k] = sspec
    dataset.info[SESSIONS_INFO_KEY] = sessions

    jobs = dict(dataset.info.get(JOBS_INFO_KEY) or {})
    for jid, jspec in inc_jobs.items():
        if jid not in jobs or on_conflict == "overwrite":
            jobs[jid] = jspec
    dataset.info[JOBS_INFO_KEY] = jobs

    fields_to_register: set[tuple[str, str, str | None]] = set()
    for plan in new_image_plans:
        for task, eid, sid in plan["anns"].keys():
            fields_to_register.add((task, eid, sid))
    for plan in update_plans:
        for task, eid, sid, _ in plan["field_writes"]:
            fields_to_register.add((task, eid, sid))

    for task, eid, sid in sorted(
        fields_to_register, key=lambda x: (x[0], x[1], x[2] or "")
    ):
        ensure_entity_field(
            dataset,
            task,  # type: ignore[arg-type]
            eid,
            session_id=sid,
            entity_type=inc_entity_types.get(eid, "human"),  # type: ignore[arg-type]
        )

    new_samples: list[fo.Sample] = []
    for plan in new_image_plans:
        kwargs: dict[str, Any] = {
            "filepath": plan["filepath"],
            "metadata": fo.ImageMetadata(
                width=int(plan["width"]), height=int(plan["height"])
            ),
            "tags": plan["tags"],
            ENTITY_LIST_FIELD: plan["elist"],
            ENTITY_SESSIONS_FIELD: plan["esessions"],
            ASSIGNED_ENTITIES_FIELD: plan["assigned"],
            SCREENING_FIELD: plan["screening"],
            SCREENING_COMPLETED_FIELD: plan["screening_done"],
            REVIEWS_FIELD: plan["reviews"],
            "coco_image_id": plan["img_id"],
        }
        for (task, eid, sid), raw_anns in plan["anns"].items():
            kwargs[entity_field_name(task, eid, sid)] = _build_fo_labels(
                task,
                raw_anns,
                cat_id_to_name,
                plan["width"],
                plan["height"],
                eid,
                sid,
            )
        new_samples.append(fo.Sample(**kwargs))
    if new_samples:
        dataset.add_samples(new_samples)

    for plan in update_plans:
        sample = plan["sample"]
        changed = False
        for task, eid, sid, container in plan["field_writes"]:
            sample[entity_field_name(task, eid, sid)] = container
            changed = True
        if plan["screening_updates"]:
            cur_t = dict(sample[SCREENING_FIELD] or {})
            cur_t.update(plan["screening_updates"])
            sample[SCREENING_FIELD] = cur_t
            changed = True
        if plan["review_updates"]:
            cur_r = (
                dict(sample[REVIEWS_FIELD] or {})
                if sample.has_field(REVIEWS_FIELD)
                else {}
            )
            cur_r.update(plan["review_updates"])
            sample[REVIEWS_FIELD] = cur_r
            changed = True
        if (
            changed
            or plan["extra_entities"]
            or plan["extra_sessions"]
            or plan["extra_assigned"]
            or plan["screening_done"]
            or plan["tags"]
        ):
            _merge_entity_meta(
                sample,
                plan["extra_entities"],
                plan["extra_sessions"],
                plan["extra_assigned"],
                plan["screening_done"],
                plan["tags"],
            )
            sample.save()

    dataset.save()
    return summary
