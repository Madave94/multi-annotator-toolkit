"""Core FiftyOne schema conventions for multi-entity datasets."""

from __future__ import annotations

import re
from typing import Literal

import fiftyone as fo

TaskType = Literal["bbox", "segm"]
VALID_TASKS: tuple[TaskType, ...] = ("bbox", "segm")

EntityType = Literal["human", "model", "consensus"]
VALID_ENTITY_TYPES: tuple[EntityType, ...] = ("human", "model", "consensus")

VERIFIED_STATUSES: frozenset[str] = frozenset({"human", "auto_accepted", "auto_edited"})
ALL_STATUSES: frozenset[str] = VERIFIED_STATUSES | frozenset({"auto_unverified"})

ENTITY_LIST_FIELD = "entity_list"
ENTITY_SESSIONS_FIELD = "entity_sessions"
ASSIGNED_ENTITIES_FIELD = "assigned_entities"
SCREENING_FIELD = "screening"
REVIEWS_FIELD = "reviews"
ENTITY_REGISTRY_KEY = "mat_entities"

_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9]+")


def sanitize_identifier(value: str) -> str:
    """Convert an entity or session ID into a valid FiftyOne field-name token."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Identifier must be a non-empty string, got {value!r}")
    token = _SANITIZE_RE.sub("_", value.strip()).strip("_").lower()
    if not token:
        raise ValueError(f"Identifier {value!r} contains no alphanumeric characters")
    return token


def entity_field_name(
    task: TaskType, entity_id: str, session_id: str | None = None
) -> str:
    """Build the canonical FiftyOne sample field name for an entity's labels."""
    if task not in VALID_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_TASKS}")
    entity_token = sanitize_identifier(entity_id)
    if session_id is None:
        return f"{task}_{entity_token}"
    session_token = sanitize_identifier(session_id)
    return f"{task}_{entity_token}_s_{session_token}"


def _embedded_doc_type_for_task(task: TaskType) -> type:
    if task == "bbox":
        return fo.Detections
    if task == "segm":
        return fo.Polylines
    raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_TASKS}")


def ensure_dataset_schema(dataset: fo.Dataset) -> fo.Dataset:
    """Ensure standard multi-entity sample fields and registry exist on `dataset`."""
    schema = dataset.get_field_schema()
    if ENTITY_LIST_FIELD not in schema:
        dataset.add_sample_field(
            ENTITY_LIST_FIELD, fo.ListField, subfield=fo.StringField
        )
    if ENTITY_SESSIONS_FIELD not in schema:
        dataset.add_sample_field(ENTITY_SESSIONS_FIELD, fo.DictField)
    if ASSIGNED_ENTITIES_FIELD not in schema:
        dataset.add_sample_field(
            ASSIGNED_ENTITIES_FIELD, fo.ListField, subfield=fo.StringField
        )
    if SCREENING_FIELD not in schema:
        dataset.add_sample_field(SCREENING_FIELD, fo.DictField)
    if REVIEWS_FIELD not in schema:
        dataset.add_sample_field(REVIEWS_FIELD, fo.DictField)
    if ENTITY_REGISTRY_KEY not in dataset.info:
        dataset.info[ENTITY_REGISTRY_KEY] = {}
        dataset.save()
    return dataset


def ensure_entity_field(
    dataset: fo.Dataset,
    task: TaskType,
    entity_id: str,
    session_id: str | None = None,
    entity_type: EntityType = "human",
) -> str:
    """Ensure the per-entity label field exists and is registered in `dataset.info`."""
    if entity_type not in VALID_ENTITY_TYPES:
        raise ValueError(
            f"Unsupported entity_type {entity_type!r}; expected one of {VALID_ENTITY_TYPES}"
        )
    ensure_dataset_schema(dataset)
    field_name = entity_field_name(task, entity_id, session_id=session_id)
    schema = dataset.get_field_schema()
    if field_name not in schema:
        dataset.add_sample_field(
            field_name,
            fo.EmbeddedDocumentField,
            embedded_doc_type=_embedded_doc_type_for_task(task),
        )
    registry = dict(dataset.info.get(ENTITY_REGISTRY_KEY, {}))
    expected_meta = {
        "task": task,
        "entity_id": entity_id,
        "session_id": session_id,
        "entity_type": entity_type,
    }
    if registry.get(field_name) != expected_meta:
        registry[field_name] = expected_meta
        dataset.info[ENTITY_REGISTRY_KEY] = registry
        dataset.save()
    return field_name


def get_entity_fields(
    dataset: fo.Dataset, task: TaskType | None = None
) -> dict[str, dict]:
    """Return registered entity fields `{field_name: {task, entity_id, session_id}}`."""
    if task is not None and task not in VALID_TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {VALID_TASKS}")
    registry = dataset.info.get(ENTITY_REGISTRY_KEY, {})
    if task is None:
        return dict(registry)
    return {k: v for k, v in registry.items() if v["task"] == task}


def get_or_create_dataset(name: str, persistent: bool = True) -> fo.Dataset:
    """Load or create a FiftyOne dataset initialized with the multi-entity schema."""
    if fo.dataset_exists(name):
        dataset = fo.load_dataset(name)
    else:
        dataset = fo.Dataset(name=name, persistent=persistent)
    dataset.persistent = persistent
    return ensure_dataset_schema(dataset)


def register_existing_field(
    dataset: fo.Dataset,
    field_name: str,
    *,
    entity_id: str | None = None,
    entity_type: EntityType = "model",
    session_id: str | None = None,
    default_status: str | None = None,
    model_name: str | None = None,
) -> dict:
    """Adopt an existing native FiftyOne `Detections` or `Polylines` field as a MAT entity.

    Registers `field_name` in `dataset.info["mat_entities"]`, stamps missing MAT provenance
    attributes (`status`, `entity_id`, `session_id`, `model_name`), and updates `entity_list`
    / `entity_sessions` on samples where the field is populated. Makes native FiftyOne
    `dataset.apply_model(...)` outputs immediately usable in both KαLOS and Auto-Label Review.
    """
    if entity_type not in VALID_ENTITY_TYPES:
        raise ValueError(
            f"Unsupported entity_type {entity_type!r}; expected one of {VALID_ENTITY_TYPES}"
        )
    ensure_dataset_schema(dataset)
    schema = dataset.get_field_schema()
    if field_name not in schema:
        raise ValueError(f"Field {field_name!r} does not exist on dataset {dataset.name!r}.")

    field = schema[field_name]
    doc_type = getattr(field, "document_type", None)
    if doc_type is fo.Detections:
        task: TaskType = "bbox"
    elif doc_type is fo.Polylines:
        task = "segm"
    else:
        raise ValueError(
            f"Field {field_name!r} must be fo.Detections or fo.Polylines, got {field!r}."
        )

    clean_eid = str(entity_id or field_name).strip()
    if not clean_eid:
        raise ValueError("entity_id must be non-empty.")
    clean_sid = (
        sanitize_identifier(session_id)
        if session_id and str(session_id).strip()
        else None
    )
    resolved_status = (
        default_status
        if default_status is not None
        else ("auto_unverified" if entity_type == "model" else "human")
    )
    if resolved_status not in ALL_STATUSES:
        raise ValueError(
            f"Invalid default_status {resolved_status!r}; expected one of {sorted(ALL_STATUSES)}"
        )
    resolved_model = model_name or (clean_eid if entity_type == "model" else None)

    registry = dict(dataset.info.get(ENTITY_REGISTRY_KEY, {}))
    registry[field_name] = {
        "task": task,
        "entity_id": clean_eid,
        "session_id": clean_sid,
        "entity_type": entity_type,
    }
    dataset.info[ENTITY_REGISTRY_KEY] = registry
    dataset.save()

    samples_updated = 0
    labels_stamped = 0
    for sample in dataset:
        container = sample[field_name]
        if container is None:
            continue
        labels = container.detections if task == "bbox" else container.polylines
        for lbl in labels:
            if not lbl.has_field("status") or lbl.get_attribute_value("status", None) not in ALL_STATUSES:
                lbl["status"] = resolved_status
            if not lbl.has_field("entity_id") or lbl.get_attribute_value("entity_id", None) is None:
                lbl["entity_id"] = clean_eid
            if clean_sid is not None and (
                not lbl.has_field("session_id") or lbl.get_attribute_value("session_id", None) is None
            ):
                lbl["session_id"] = clean_sid
            if resolved_model is not None and (
                not lbl.has_field("model_name") or lbl.get_attribute_value("model_name", None) is None
            ):
                lbl["model_name"] = resolved_model
            labels_stamped += 1

        elist = list(sample[ENTITY_LIST_FIELD] or [])
        if clean_eid not in elist:
            elist.append(clean_eid)
            sample[ENTITY_LIST_FIELD] = elist

        if clean_sid is not None:
            esessions = {
                k: list(v) for k, v in (sample[ENTITY_SESSIONS_FIELD] or {}).items()
            }
            cur_s = esessions.setdefault(clean_eid, [])
            if clean_sid not in cur_s:
                cur_s.append(clean_sid)
                sample[ENTITY_SESSIONS_FIELD] = esessions

        sample.save()
        samples_updated += 1

    return {
        "field_name": field_name,
        "task": task,
        "entity_id": clean_eid,
        "entity_type": entity_type,
        "session_id": clean_sid,
        "samples_updated": samples_updated,
        "labels_stamped": labels_stamped,
    }
