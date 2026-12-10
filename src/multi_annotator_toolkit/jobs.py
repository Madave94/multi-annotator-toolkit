"""Job definitions and configurable Quality Screening schema stored in FiftyOne dataset.info."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Literal

import fiftyone as fo

from multi_annotator_toolkit.annotations import assign_entities, mark_entity_completed
from multi_annotator_toolkit.schema import (
    ENTITY_LIST_FIELD,
    ENTITY_SESSIONS_FIELD,
    REVIEWS_FIELD,
    SCREENING_FIELD,
    ensure_dataset_schema,
    entity_field_name,
    sanitize_identifier,
)

JobTaskType = Literal["screening", "bbox", "segm"]
VALID_JOB_TYPES: tuple[JobTaskType, ...] = ("screening", "bbox", "segm")
VALID_SCREENING_FIELD_TYPES = ("bool", "choice", "multi_choice", "number")
VALID_REVIEW_STATUSES = ("approved", "rejected")

JOBS_INFO_KEY = "mat_jobs"
SESSIONS_INFO_KEY = "mat_sessions"
SCREENING_SCHEMA_INFO_KEY = "mat_screening_schema"
SCREENING_COMPLETED_FIELD = "screening_completed_entities"
REVIEW_REASONS_INFO_KEY = "mat_review_reasons"

DEFAULT_REVIEW_REASONS: dict[str, list[str]] = {
    "instance": [
        "Localization faulty",
        "Too small",
        "Too large",
        "Wrong class",
        "False positive",
        "Duplicate",
    ],
    "image": [
        "Missed instance",
    ],
}

DEFAULT_SCREENING_SCHEMA: list[dict[str, Any]] = [
    {"key": "usable", "label": "Usable for Annotation", "type": "bool", "default": True},
    {"key": "blurry", "label": "Blurry", "type": "bool", "default": False},
    {
        "key": "quality",
        "label": "Image Quality",
        "type": "choice",
        "options": ["good", "acceptable", "poor"],
        "default": "good",
    },
    {
        "key": "gsd",
        "label": "GSD (mm/px)",
        "type": "number",
        "min": 0.0,
        "step": 0.1,
    },
]


def validate_screening_schema(fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate a list of structured quality-screening attribute definitions (fail-fast)."""
    if not isinstance(fields, list):
        raise ValueError("Screening schema must be a list of field specs.")
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for spec in fields:
        if not isinstance(spec, dict):
            raise ValueError(f"Each screening field must be a dict, got {type(spec).__name__}")
        key = str(spec.get("key", "")).strip()
        if not key:
            raise ValueError("Screening field missing non-empty 'key'.")
        if key in seen:
            raise ValueError(f"Duplicate screening field key: {key!r}")
        seen.add(key)

        ftype = spec.get("type")
        if ftype not in VALID_SCREENING_FIELD_TYPES:
            raise ValueError(
                f"Invalid screening field type {ftype!r} for {key!r}; expected one of {VALID_SCREENING_FIELD_TYPES}"
            )
        entry: dict[str, Any] = {
            "key": key,
            "label": str(spec.get("label") or key),
            "type": ftype,
        }
        if ftype in ("choice", "multi_choice"):
            opts = spec.get("options")
            if not isinstance(opts, list) or len(opts) < 2:
                raise ValueError(
                    f"Screening field {key!r} ({ftype}) requires 'options' list with >= 2 choices."
                )
            entry["options"] = [str(o) for o in opts]
        if ftype == "number":
            for num_k in ("min", "max", "step"):
                if spec.get(num_k) is not None:
                    entry[num_k] = float(spec[num_k])
        if "default" in spec:
            entry["default"] = spec["default"]
        if "required" in spec:
            entry["required"] = bool(spec["required"])
        validated.append(entry)
    return validated


def validate_screening_values(
    schema: list[dict[str, Any]], values: dict[str, Any]
) -> None:
    """Fail-fast if any required screening field is missing or invalid."""
    if not isinstance(values, dict):
        raise ValueError("Screening values must be a mapping.")
    missing: list[str] = []
    for field in schema:
        key = field["key"]
        label = field.get("label") or key
        ftype = field["type"]
        is_req = field.get("required", ftype != "multi_choice")
        val = values.get(key)

        if ftype == "bool":
            if is_req and not isinstance(val, bool):
                missing.append(label)
        elif ftype == "choice":
            if is_req and val not in field["options"]:
                missing.append(label)
        elif ftype == "number":
            if is_req and (val is None or isinstance(val, bool) or not isinstance(val, (int, float))):
                missing.append(label)
        elif ftype == "multi_choice":
            if is_req and (not isinstance(val, list) or len(val) == 0):
                missing.append(label)

    if missing:
        raise ValueError(f"Missing required screening field(s): {', '.join(missing)}")


def set_screening_schema(dataset: fo.Dataset, fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and persist the dataset-level quality-screening schema."""
    ensure_dataset_schema(dataset)
    clean = validate_screening_schema(fields)
    dataset.info[SCREENING_SCHEMA_INFO_KEY] = clean
    dataset.save()
    return clean


def get_screening_schema(dataset: fo.Dataset) -> list[dict[str, Any]]:
    """Return the dataset's quality-screening schema (or DEFAULT_SCREENING_SCHEMA if unset)."""
    if SCREENING_SCHEMA_INFO_KEY in dataset.info:
        return list(dataset.info[SCREENING_SCHEMA_INFO_KEY] or [])
    return list(DEFAULT_SCREENING_SCHEMA)


def validate_review_reasons(reasons: dict[str, Any]) -> dict[str, list[str]]:
    """Validate configurable instance/image review reason chips (fail-fast)."""
    if not isinstance(reasons, dict):
        raise ValueError("review_reasons must be a mapping with 'instance' and/or 'image' lists.")
    clean: dict[str, list[str]] = {}
    for scope in ("instance", "image"):
        raw = reasons.get(scope, DEFAULT_REVIEW_REASONS[scope])
        if not isinstance(raw, list) or any(not str(x).strip() for x in raw):
            raise ValueError(f"review_reasons[{scope!r}] must be a list of non-empty strings.")
        clean[scope] = list(dict.fromkeys(str(x).strip() for x in raw))
    return clean


def set_review_reasons(dataset: fo.Dataset, reasons: dict[str, Any]) -> dict[str, list[str]]:
    """Validate and persist configurable review reason chips on `dataset.info`."""
    ensure_dataset_schema(dataset)
    clean = validate_review_reasons(reasons)
    dataset.info[REVIEW_REASONS_INFO_KEY] = clean
    dataset.save()
    return clean


def get_review_reasons(dataset: fo.Dataset) -> dict[str, list[str]]:
    """Return the dataset's configured review reasons (or DEFAULT_REVIEW_REASONS)."""
    if REVIEW_REASONS_INFO_KEY in dataset.info and isinstance(dataset.info[REVIEW_REASONS_INFO_KEY], dict):
        raw = dataset.info[REVIEW_REASONS_INFO_KEY]
        return {
            "instance": list(raw.get("instance", DEFAULT_REVIEW_REASONS["instance"])),
            "image": list(raw.get("image", DEFAULT_REVIEW_REASONS["image"])),
        }
    return {
        "instance": list(DEFAULT_REVIEW_REASONS["instance"]),
        "image": list(DEFAULT_REVIEW_REASONS["image"]),
    }


def _ensure_screening_completed_field(dataset: fo.Dataset) -> None:
    if SCREENING_COMPLETED_FIELD not in dataset.get_field_schema():
        dataset.add_sample_field(
            SCREENING_COMPLETED_FIELD, fo.ListField, subfield=fo.StringField
        )


def job_tag_for_id(job_id: str) -> str:
    return f"job:{sanitize_identifier(job_id)}"


def create_session(
    dataset: fo.Dataset,
    session_id: str,
    *,
    name: str = "",
    description: str = "",
) -> dict[str, Any]:
    """Register a named annotation session with an optional description."""
    ensure_dataset_schema(dataset)
    clean_sid = sanitize_identifier(session_id)
    sessions = dict(dataset.info.get(SESSIONS_INFO_KEY, {}))
    if clean_sid in sessions:
        raise ValueError(f"Session {clean_sid!r} already exists.")
    entry = {
        "session_id": clean_sid,
        "name": (name or "").strip() or clean_sid,
        "description": (description or "").strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    sessions[clean_sid] = entry
    dataset.info[SESSIONS_INFO_KEY] = sessions
    dataset.save()
    return entry


def list_sessions(dataset: fo.Dataset) -> list[dict[str, Any]]:
    """Return all registered sessions sorted by session_id."""
    sessions = dict(dataset.info.get(SESSIONS_INFO_KEY, {}))
    return [dict(sessions[k]) for k in sorted(sessions.keys())]


def delete_session(dataset: fo.Dataset, session_id: str) -> dict[str, Any]:
    """Delete a registered session (blocked if any job references it)."""
    clean_sid = sanitize_identifier(session_id)
    sessions = dict(dataset.info.get(SESSIONS_INFO_KEY, {}))
    if clean_sid not in sessions:
        raise KeyError(f"Session {clean_sid!r} not found.")
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    referencing = [
        j["name"] for j in jobs.values() if (j.get("session_id") or None) == clean_sid
    ]
    if referencing:
        raise ValueError(
            f"Cannot delete session {clean_sid!r}: still used by job(s) {referencing}."
        )
    sessions.pop(clean_sid)
    dataset.info[SESSIONS_INFO_KEY] = sessions
    dataset.save()
    return {"deleted_session_id": clean_sid}


def _check_assignment_collisions(
    root_dataset: fo.Dataset,
    *,
    task_type: str,
    session_id: str | None,
    entity_ids: list[str],
    sample_ids: set[str],
    exclude_job_id: str | None = None,
) -> None:
    """Fail-fast if any `(sample_id, task_type, entity_id, session_id)` is already in another job."""
    jobs = dict(root_dataset.info.get(JOBS_INFO_KEY, {}))
    norm_sess = sanitize_identifier(session_id) if session_id else None
    ent_set = set(entity_ids)

    for other_id, other in jobs.items():
        if other_id == exclude_job_id:
            continue
        if other.get("task_type") != task_type:
            continue
        other_sess = (
            sanitize_identifier(other["session_id"]) if other.get("session_id") else None
        )
        if other_sess != norm_sess:
            continue
        overlap_entities = ent_set & set(other.get("entity_ids") or [])
        if not overlap_entities:
            continue
        other_samples = set(root_dataset.match_tags(other["job_tag"]).values("id"))
        overlap_samples = sample_ids & other_samples
        if overlap_samples:
            sess_str = f" (session={norm_sess})" if norm_sess else ""
            raise ValueError(
                f"Duplicate assignment conflict with job {other['name']!r}{sess_str}: "
                f"user(s) {sorted(overlap_entities)} already assigned to {len(overlap_samples)} "
                f"overlapping image(s) for task {task_type!r}. "
                f"Edit the existing job or assign a different session."
            )


def _validate_reviewers(entities: list[str], reviewers: list[str]) -> None:
    """When reviewers are configured, ensure full coverage: every reviewer has
    at least one other annotator to review, and every annotator has at least
    one eligible reviewer other than themselves."""
    if not reviewers:
        return
    for r in reviewers:
        if not any(e != r for e in entities):
            raise ValueError(
                f"Reviewer {r!r} cannot be assigned when they are the only annotator in the job."
            )
    uncovered = [e for e in entities if not any(r != e for r in reviewers)]
    if uncovered:
        names = ", ".join(repr(e) for e in uncovered)
        raise ValueError(
            f"Full review coverage required: annotator(s) {names} have no eligible reviewer "
            "(reviewers cannot review themselves). Add another reviewer or split into separate jobs."
        )


def create_job(
    samples: fo.Dataset | fo.DatasetView,
    *,
    name: str,
    task_type: JobTaskType,
    entity_ids: Iterable[str],
    reviewer_ids: Iterable[str] | None = None,
    autolabel_models: Iterable[str] | None = None,
    job_id: str | None = None,
    session_id: str | None = None,
    classes: list[str] | None = None,
    screening_schema: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create or update a single-task job (`screening`, `bbox`, or `segm`) on `samples`."""
    if task_type not in VALID_JOB_TYPES:
        raise ValueError(
            f"Unsupported job task_type {task_type!r}; expected one of {VALID_JOB_TYPES}"
        )
    if not name or not name.strip():
        raise ValueError("Job name must be non-empty.")

    entities = [e.strip() for e in entity_ids if str(e).strip()]
    if not entities:
        raise ValueError("Job must be assigned to at least one entity_id.")

    root_dataset = samples._dataset
    ensure_dataset_schema(root_dataset)
    _ensure_screening_completed_field(root_dataset)

    clean_id = sanitize_identifier(job_id or name)
    tag = job_tag_for_id(clean_id)
    norm_session = sanitize_identifier(session_id) if session_id and str(session_id).strip() else None
    target_ids = set(samples.values("id"))
    if not target_ids:
        raise ValueError("Cannot create a job on an empty dataset/view.")

    _check_assignment_collisions(
        root_dataset,
        task_type=task_type,
        session_id=norm_session,
        entity_ids=entities,
        sample_ids=target_ids,
        exclude_job_id=clean_id,
    )

    reviewers = list(dict.fromkeys(str(r).strip() for r in (reviewer_ids or []) if str(r).strip()))
    _validate_reviewers(entities, reviewers)

    assign_entities(samples, entities, job_tag=tag)

    validated_screening = (
        validate_screening_schema(screening_schema) if screening_schema is not None else None
    )
    resolved_classes = (
        [str(c) for c in classes if str(c).strip()]
        if classes is not None
        else list(root_dataset.default_classes or [])
    )

    models = (
        list(dict.fromkeys(str(m).strip() for m in (autolabel_models or []) if str(m).strip()))
        if task_type in ("bbox", "segm")
        else []
    )
    job_spec: dict[str, Any] = {
        "job_id": clean_id,
        "name": name.strip(),
        "task_type": task_type,
        "entity_ids": entities,
        "reviewer_ids": reviewers,
        "autolabel_models": models,
        "session_id": norm_session,
        "job_tag": tag,
        "classes": resolved_classes,
        "screening_schema": validated_screening,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    jobs = dict(root_dataset.info.get(JOBS_INFO_KEY, {}))
    jobs[clean_id] = job_spec
    root_dataset.info[JOBS_INFO_KEY] = jobs
    root_dataset.save()
    return job_spec


def is_sample_completed_for_job(
    sample: fo.Sample, job: dict[str, Any], entity_id: str
) -> bool:
    """Check whether `entity_id` has completed `sample` for `job`."""
    if job["task_type"] == "screening":
        done = (
            list(sample[SCREENING_COMPLETED_FIELD] or [])
            if sample.has_field(SCREENING_COMPLETED_FIELD)
            else []
        )
        return entity_id in done

    sess_id = job.get("session_id")
    if sess_id:
        esessions = dict(sample[ENTITY_SESSIONS_FIELD] or {})
        return str(sess_id) in [str(s) for s in esessions.get(entity_id, [])]
    return entity_id in list(sample[ENTITY_LIST_FIELD] or [])


def mark_screening_completed(
    dataset: fo.Dataset,
    sample_id: str,
    entity_id: str,
    screening_values: dict[str, Any],
    completed: bool = True,
) -> None:
    """Save per-entity quality-screening attributes on `sample_id` and mark screening done."""
    clean_eid = str(entity_id).strip()
    if not clean_eid:
        raise ValueError("entity_id must be a non-empty string.")
    ensure_dataset_schema(dataset)
    _ensure_screening_completed_field(dataset)
    sample = dataset[sample_id]
    all_screening = {
        k: dict(v) for k, v in (sample[SCREENING_FIELD] or {}).items() if isinstance(v, dict)
    }
    ent_screening = dict(all_screening.get(clean_eid) or {})
    ent_screening.update(screening_values)
    all_screening[clean_eid] = ent_screening
    sample[SCREENING_FIELD] = all_screening

    done = list(sample[SCREENING_COMPLETED_FIELD] or [])
    if completed and clean_eid not in done:
        done.append(clean_eid)
    elif not completed and clean_eid in done:
        done.remove(clean_eid)
    sample[SCREENING_COMPLETED_FIELD] = done
    sample.save()


def list_jobs(
    dataset: fo.Dataset, entity_id: str | None = None
) -> list[dict[str, Any]]:
    """List jobs with live per-entity progress counts."""
    ensure_dataset_schema(dataset)
    _ensure_screening_completed_field(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    results: list[dict[str, Any]] = []

    for jid in sorted(jobs.keys()):
        job = dict(jobs[jid])
        if entity_id is not None and entity_id not in job["entity_ids"]:
            continue
        view = dataset.match_tags(job["job_tag"])
        total = len(view)
        progress: dict[str, int] = {eid: 0 for eid in job["entity_ids"]}
        if total > 0:
            if job["task_type"] == "screening":
                for done in view.values(SCREENING_COMPLETED_FIELD):
                    if not done:
                        continue
                    done_set = set(done)
                    for eid in job["entity_ids"]:
                        if eid in done_set:
                            progress[eid] += 1
            elif job.get("session_id"):
                sess_str = str(job["session_id"])
                for esess in view.values(ENTITY_SESSIONS_FIELD):
                    if not isinstance(esess, dict):
                        continue
                    for eid in job["entity_ids"]:
                        if sess_str in [str(s) for s in (esess.get(eid) or [])]:
                            progress[eid] += 1
            else:
                for ents in view.values(ENTITY_LIST_FIELD):
                    if not ents:
                        continue
                    ent_set = set(ents)
                    for eid in job["entity_ids"]:
                        if eid in ent_set:
                            progress[eid] += 1
        job["total_samples"] = total
        job["progress"] = progress
        if entity_id is not None:
            job["my_completed"] = progress.get(entity_id, 0)
        results.append(job)

    return results


def sample_has_job_work(sample: fo.Sample, job: dict[str, Any]) -> bool:
    """Return True if any assigned entity has completed or saved work on `sample` for `job`."""
    task = job["task_type"]
    sess_id = job.get("session_id")
    for eid in job["entity_ids"]:
        if is_sample_completed_for_job(sample, job, eid):
            return True
        if task in ("bbox", "segm"):
            fname = entity_field_name(task, eid, session_id=sess_id)
            if sample.has_field(fname) and sample[fname] is not None:
                container = sample[fname]
                labels = container.detections if task == "bbox" else container.polylines
                if len(labels) > 0:
                    return True
        elif task == "screening":
            scr = sample[SCREENING_FIELD] or {}
            if isinstance(scr, dict) and isinstance(scr.get(eid), dict) and len(scr[eid]) > 0:
                return True
    return False


def get_job_details(dataset: fo.Dataset, job_id: str) -> dict[str, Any]:
    """Return a job spec along with its current sample_ids, locked_sample_ids, and locked_entity_ids."""
    ensure_dataset_schema(dataset)
    _ensure_screening_completed_field(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    job = jobs.get(job_id)
    if job is None:
        raise KeyError(f"Job {job_id!r} not found.")

    view = dataset.match_tags(job["job_tag"])
    sample_ids: list[str] = []
    locked_sample_ids: list[str] = []
    locked_entities: set[str] = set()

    for sample in view:
        sample_ids.append(sample.id)
        if sample_has_job_work(sample, job):
            locked_sample_ids.append(sample.id)
        for eid in job["entity_ids"]:
            if is_sample_completed_for_job(sample, job, eid):
                locked_entities.add(eid)

    return {
        "job": dict(job),
        "sample_ids": sample_ids,
        "locked_sample_ids": locked_sample_ids,
        "locked_entity_ids": sorted(locked_entities),
    }


def update_job(
    dataset: fo.Dataset,
    job_id: str,
    *,
    name: str | None = None,
    entity_ids: Iterable[str] | None = None,
    reviewer_ids: Iterable[str] | None = None,
    autolabel_models: Iterable[str] | None = None,
    sample_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Update an existing job's name, assigned users, and/or sample set.

    Fail-fast protections:
    - Refuses to remove any sample that already has saved/completed work for this job.
    - Refuses to remove any entity that already has completed work in this job.
    """
    details = get_job_details(dataset, job_id)
    job = details["job"]
    cur_sample_ids = set(details["sample_ids"])
    locked_sample_ids = set(details["locked_sample_ids"])
    locked_entity_ids = set(details["locked_entity_ids"])

    if name is not None:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Job name must be non-empty.")
        job["name"] = clean_name

    new_entities = (
        list(dict.fromkeys(e.strip() for e in entity_ids if str(e).strip()))
        if entity_ids is not None
        else list(job["entity_ids"])
    )
    if not new_entities:
        raise ValueError("Job must be assigned to at least one entity_id.")

    removed_locked_entities = locked_entity_ids - set(new_entities)
    if removed_locked_entities:
        raise ValueError(
            f"Cannot remove user(s) with completed work in this job: {sorted(removed_locked_entities)}."
        )

    new_sample_ids = (
        list(dict.fromkeys(str(sid) for sid in sample_ids))
        if sample_ids is not None
        else list(details["sample_ids"])
    )
    if not new_sample_ids:
        raise ValueError("Job must contain at least one image.")

    removed_locked_samples = locked_sample_ids - set(new_sample_ids)
    if removed_locked_samples:
        raise ValueError(
            f"Cannot remove {len(removed_locked_samples)} image(s) that already have annotations/screening in this job."
        )

    _check_assignment_collisions(
        dataset,
        task_type=job["task_type"],
        session_id=job.get("session_id"),
        entity_ids=new_entities,
        sample_ids=set(new_sample_ids),
        exclude_job_id=job_id,
    )

    new_reviewers = (
        list(dict.fromkeys(str(r).strip() for r in reviewer_ids if str(r).strip()))
        if reviewer_ids is not None
        else list(job.get("reviewer_ids") or [])
    )
    _validate_reviewers(new_entities, new_reviewers)

    # Remove job_tag from safely removed samples (no work exists on them)
    tag = job["job_tag"]
    to_remove = cur_sample_ids - set(new_sample_ids)
    for sid in to_remove:
        sample = dataset[sid]
        if tag in sample.tags:
            sample.tags = [t for t in sample.tags if t != tag]
            sample.save()

    # Tag & assign all current/new samples in the job
    view = dataset.select(new_sample_ids)
    assign_entities(view, new_entities, job_tag=tag)

    job["entity_ids"] = new_entities
    job["reviewer_ids"] = new_reviewers
    if autolabel_models is not None and job["task_type"] in ("bbox", "segm"):
        job["autolabel_models"] = list(
            dict.fromkeys(str(m).strip() for m in autolabel_models if str(m).strip())
        )
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    jobs[job_id] = job
    dataset.info[JOBS_INFO_KEY] = jobs
    dataset.save()
    return job


def delete_job(dataset: fo.Dataset, job_id: str) -> dict[str, Any]:
    """Delete a job definition, its `job:*` sample tag, its review records,
    and all job-specific annotations/screening for `(task_type, entity_ids, session_id)` on its samples.
    """
    ensure_dataset_schema(dataset)
    _ensure_screening_completed_field(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    job = jobs.pop(job_id, None)
    if job is None:
        raise KeyError(f"Job {job_id!r} not found.")

    tag = job["job_tag"]
    task = job["task_type"]
    sess_id = job.get("session_id")
    job_entities = list(job.get("entity_ids") or [])
    other_task = "segm" if task == "bbox" else "bbox"
    rev_prefix = f"{sanitize_identifier(job_id)}:"

    view = dataset.match_tags(tag)
    removed_from_samples = 0
    for sample in view:
        if tag in sample.tags:
            sample.tags = [t for t in sample.tags if t != tag]

        # Delete job-specific review records
        if sample.has_field(REVIEWS_FIELD) and isinstance(sample[REVIEWS_FIELD], dict):
            cur_revs = dict(sample[REVIEWS_FIELD])
            sample[REVIEWS_FIELD] = {
                k: v for k, v in cur_revs.items() if not k.startswith(rev_prefix)
            }

        # Delete job-specific annotations / screening for this job's entities & session
        if task == "screening":
            cur_scr = dict(sample[SCREENING_FIELD] or {})
            done_scr = list(sample[SCREENING_COMPLETED_FIELD] or [])
            for eid in job_entities:
                cur_scr.pop(eid, None)
                if eid in done_scr:
                    done_scr.remove(eid)
            sample[SCREENING_FIELD] = cur_scr
            sample[SCREENING_COMPLETED_FIELD] = done_scr
        else:
            elist = list(sample[ENTITY_LIST_FIELD] or [])
            esessions = {
                k: list(v) for k, v in (sample[ENTITY_SESSIONS_FIELD] or {}).items()
            }
            for eid in job_entities:
                fname = entity_field_name(task, eid, session_id=sess_id)
                if sample.has_field(fname):
                    sample[fname] = None
                # Only remove entity completion if the other geometry task isn't present on this sample
                other_fname = entity_field_name(other_task, eid, session_id=sess_id)
                has_other = (
                    sample.has_field(other_fname) and sample[other_fname] is not None
                )
                if not has_other:
                    if sess_id:
                        if eid in esessions and str(sess_id) in [str(s) for s in esessions[eid]]:
                            esessions[eid] = [s for s in esessions[eid] if str(s) != str(sess_id)]
                            if not esessions[eid]:
                                esessions.pop(eid, None)
                                if eid in elist:
                                    elist.remove(eid)
                    elif eid in elist:
                        elist.remove(eid)
            sample[ENTITY_LIST_FIELD] = elist
            sample[ENTITY_SESSIONS_FIELD] = esessions

        sample.save()
        removed_from_samples += 1

    dataset.info[JOBS_INFO_KEY] = jobs
    dataset.save()
    return {"deleted_job_id": job_id, "samples_updated": removed_from_samples}


def review_key(job_id: str, entity_id: str) -> str:
    return f"{sanitize_identifier(job_id)}:{entity_id.strip()}"


def get_sample_review(sample: fo.Sample, job_id: str, entity_id: str) -> dict[str, Any] | None:
    """Return the latest review record for `(job_id, entity_id)` on `sample`, or None."""
    if not sample.has_field(REVIEWS_FIELD):
        return None
    reviews = sample[REVIEWS_FIELD] or {}
    rec = reviews.get(review_key(job_id, entity_id))
    return dict(rec) if isinstance(rec, dict) else None


def save_sample_review(
    dataset: fo.Dataset,
    sample_id: str,
    job_id: str,
    target_entity_id: str,
    reviewer_id: str,
    *,
    status: str,
    image_tags: list[str] | None = None,
    comment: str = "",
    instance_issues: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Record an image + optional per-instance review without modifying the annotator's shapes.

    If `status == "rejected"`, automatically unmarks the sample as completed for `target_entity_id`
    so it reappears as Pending with the reviewer's feedback.
    """
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review status {status!r}; expected one of {VALID_REVIEW_STATUSES}."
        )
    if str(reviewer_id).strip() == str(target_entity_id).strip():
        raise ValueError("Reviewers cannot review their own annotations.")
    ensure_dataset_schema(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    job = jobs.get(job_id)
    if job is None:
        raise KeyError(f"Job {job_id!r} not found.")

    clean_issues: dict[str, dict[str, Any]] = {}
    for inst_id, raw in (instance_issues or {}).items():
        if not isinstance(raw, dict):
            continue
        tags = list(dict.fromkeys(str(t).strip() for t in (raw.get("tags") or []) if str(t).strip()))
        note = str(raw.get("comment") or "").strip()
        if tags or note:
            clean_issues[str(inst_id)] = {"tags": tags, "comment": note}

    record: dict[str, Any] = {
        "status": status,
        "reviewer": str(reviewer_id).strip(),
        "image_tags": list(dict.fromkeys(str(t).strip() for t in (image_tags or []) if str(t).strip())),
        "comment": str(comment or "").strip(),
        "instance_issues": clean_issues,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    sample = dataset[sample_id]
    reviews = dict(sample[REVIEWS_FIELD] or {})
    reviews[review_key(job_id, target_entity_id)] = record
    sample[REVIEWS_FIELD] = reviews
    sample.save()

    if status == "rejected":
        if job["task_type"] == "screening":
            mark_screening_completed(dataset, sample_id, target_entity_id, {}, completed=False)
        else:
            mark_entity_completed(
                dataset,
                sample_id,
                target_entity_id,
                completed=False,
                session_id=job.get("session_id"),
            )

    return record


def list_review_jobs(
    dataset: fo.Dataset,
    reviewer_id: str | None = None,
    *,
    exclude_entity_id: str | None = None,
) -> list[dict[str, Any]]:
    """List jobs assigned to `reviewer_id` (or all jobs with reviewers if None) with review counts."""
    ensure_dataset_schema(dataset)
    _ensure_screening_completed_field(dataset)
    jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
    results: list[dict[str, Any]] = []
    skip_eid = exclude_entity_id if exclude_entity_id is not None else reviewer_id

    for jid in sorted(jobs.keys()):
        job = dict(jobs[jid])
        reviewers = list(job.get("reviewer_ids") or [])
        if reviewer_id is not None and reviewer_id not in reviewers:
            continue
        if reviewer_id is None and not reviewers:
            continue

        view = dataset.match_tags(job["job_tag"])
        pending_review = 0
        approved = 0
        rejected = 0
        for sample in view:
            for eid in job["entity_ids"]:
                if skip_eid and eid == skip_eid:
                    continue
                rev = get_sample_review(sample, jid, eid)
                done = is_sample_completed_for_job(sample, job, eid)
                if rev and rev.get("status") == "approved" and done:
                    approved += 1
                elif rev and rev.get("status") == "rejected" and not done:
                    rejected += 1
                elif done:
                    pending_review += 1
        job["review_stats"] = {
            "pending_review": pending_review,
            "approved": approved,
            "rejected": rejected,
        }
        results.append(job)

    return results
