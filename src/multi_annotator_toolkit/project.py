"""Project configuration (`project.yaml`) and `mat-config` schema sync."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import fiftyone as fo
import yaml

CLASS_COLORS_INFO_KEY = "mat_class_colors"
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def validate_class_colors(raw_colors: Any) -> dict[str, str]:
    """Validate optional `class_colors` mapping (`class_name -> '#RRGGBB'`)."""
    if not isinstance(raw_colors, dict):
        raise ValueError("Project config 'class_colors' must be a mapping of class name -> '#RRGGBB'.")
    clean: dict[str, str] = {}
    for k, v in raw_colors.items():
        cls_name = str(k).strip()
        color = str(v).strip()
        if not cls_name:
            raise ValueError("Empty class name in 'class_colors'.")
        if not _HEX_COLOR_RE.match(color):
            raise ValueError(
                f"Invalid hex color {color!r} for class {cls_name!r}; expected '#RRGGBB' (e.g. '#ef4444')."
            )
        clean[cls_name] = color.lower()
    return clean

from multi_annotator_toolkit.io_yolo import IMAGE_EXTENSIONS
from multi_annotator_toolkit.jobs import (
    SCREENING_SCHEMA_INFO_KEY,
    set_review_reasons,
    set_screening_schema,
    validate_review_reasons,
    validate_screening_schema,
)
from multi_annotator_toolkit.schema import (
    ASSIGNED_ENTITIES_FIELD,
    ENTITY_LIST_FIELD,
    ENTITY_SESSIONS_FIELD,
    SCREENING_FIELD,
    get_entity_fields,
    get_or_create_dataset,
)


def load_project_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a `project.yaml` file (paths resolved relative to the YAML file)."""
    cfg_file = Path(config_path).resolve()
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Project config file not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Project config must be a YAML mapping: {cfg_file}")

    dataset_name = str(raw.get("dataset", "")).strip()
    if not dataset_name:
        raise ValueError("Project config missing non-empty 'dataset' name.")

    images_dir_raw = raw.get("images_dir")
    images_dir = (
        (cfg_file.parent / str(images_dir_raw)).resolve()
        if images_dir_raw
        else None
    )

    raw_classes = raw.get("classes") or []
    if not isinstance(raw_classes, list) or any(not str(c).strip() for c in raw_classes):
        raise ValueError("Project config 'classes' must be a list of non-empty strings.")
    classes = list(dict.fromkeys(str(c).strip() for c in raw_classes))

    raw_class_colors = raw.get("class_colors")
    class_colors = (
        validate_class_colors(raw_class_colors) if raw_class_colors is not None else {}
    )

    raw_screening = raw.get("screening_schema")
    screening_schema = (
        validate_screening_schema(raw_screening) if raw_screening is not None else []
    )
    raw_review_reasons = raw.get("review_reasons")
    review_reasons = (
        validate_review_reasons(raw_review_reasons)
        if raw_review_reasons is not None
        else None
    )

    return {
        "config_path": str(cfg_file),
        "dataset": dataset_name,
        "images_dir": images_dir,
        "classes": classes,
        "class_colors": class_colors,
        "screening_schema": screening_schema,
        "review_reasons": review_reasons,
    }


def _count_class_usage(dataset: fo.Dataset, class_name: str) -> tuple[int, int]:
    """Return `(impacted_samples, impacted_instances)` for `class_name` across all entity fields."""
    fields = get_entity_fields(dataset)
    if not fields:
        return 0, 0
    impacted_samples = 0
    impacted_instances = 0
    for sample in dataset:
        sample_hits = 0
        for fname, meta in fields.items():
            container = sample[fname]
            if container is None:
                continue
            labels = (
                container.detections
                if meta["task"] == "bbox"
                else container.polylines
            )
            sample_hits += sum(1 for lbl in labels if lbl.label == class_name)
        if sample_hits > 0:
            impacted_samples += 1
            impacted_instances += sample_hits
    return impacted_samples, impacted_instances


def _count_screening_usage(dataset: fo.Dataset, key: str) -> int:
    """Return number of samples where any entity stores a non-None value for `screening[eid][key]`."""
    count = 0
    for screening_map in dataset.values(SCREENING_FIELD):
        if not isinstance(screening_map, dict):
            continue
        if any(
            isinstance(ent_vals, dict) and ent_vals.get(key) is not None
            for ent_vals in screening_map.values()
        ):
            count += 1
    return count


def apply_project_config(
    config_path: str | Path,
    *,
    sync_images: bool = True,
    reset: bool = False,
    persistent: bool = True,
) -> dict[str, Any]:
    """Create or update a FiftyOne dataset from `project.yaml`.

    - Hard-blocks (`ValueError`) if a screening field changes `type` while existing samples hold values.
    - Non-destructively updates visible `classes` and `screening_schema` (never deletes existing
      sample annotations or screening values) and reports impacted samples/instances + undo hints.
    - Appends any new image files from `images_dir` when `sync_images=True`.
    """
    cfg = load_project_config(config_path)
    dataset_name = cfg["dataset"]

    if reset and fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    dataset = get_or_create_dataset(dataset_name, persistent=persistent)

    old_classes = list(dataset.default_classes or [])
    old_screening = list(dataset.info.get(SCREENING_SCHEMA_INFO_KEY) or [])
    old_screening_by_key = {f["key"]: f for f in old_screening}
    new_screening_by_key = {f["key"]: f for f in cfg["screening_schema"]}

    for key, new_spec in new_screening_by_key.items():
        old_spec = old_screening_by_key.get(key)
        if old_spec and old_spec["type"] != new_spec["type"]:
            used = _count_screening_usage(dataset, key)
            if used > 0:
                raise ValueError(
                    f"Type conflict for screening field {key!r}: cannot change "
                    f"{old_spec['type']!r} -> {new_spec['type']!r} because {used} sample(s) "
                    f"already store values for {key!r}. Use a new field key or pass --reset."
                )

    removed_classes_impact: list[dict[str, Any]] = []
    for cls in old_classes:
        if cls not in cfg["classes"]:
            n_samples, n_inst = _count_class_usage(dataset, cls)
            if n_samples > 0:
                removed_classes_impact.append(
                    {
                        "class": cls,
                        "impacted_samples": n_samples,
                        "impacted_instances": n_inst,
                        "undo_hint": f"Re-add '{cls}' under 'classes:' in {cfg['config_path']}",
                    }
                )

    removed_screening_impact: list[dict[str, Any]] = []
    for key, old_spec in old_screening_by_key.items():
        if key not in new_screening_by_key:
            n_samples = _count_screening_usage(dataset, key)
            if n_samples > 0:
                removed_screening_impact.append(
                    {
                        "key": key,
                        "impacted_samples": n_samples,
                        "undo_hint": (
                            f"Re-add field key '{key}' (type: {old_spec['type']}) "
                            f"under 'screening_schema:' in {cfg['config_path']}"
                        ),
                    }
                )

    dataset.default_classes = cfg["classes"]
    dataset.info[CLASS_COLORS_INFO_KEY] = dict(cfg.get("class_colors") or {})
    set_screening_schema(dataset, cfg["screening_schema"])
    if cfg.get("review_reasons") is not None:
        set_review_reasons(dataset, cfg["review_reasons"])

    added_images = 0
    images_dir: Path | None = cfg["images_dir"]
    if sync_images and images_dir is not None:
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Configured images_dir not found: {images_dir}")
        existing_fps = {str(Path(fp).resolve()) for fp in dataset.values("filepath")}
        new_samples: list[fo.Sample] = []
        for path in sorted(images_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            resolved = str(path.resolve())
            if resolved not in existing_fps:
                new_samples.append(
                    fo.Sample(
                        filepath=resolved,
                        **{
                            ENTITY_LIST_FIELD: [],
                            ENTITY_SESSIONS_FIELD: {},
                            ASSIGNED_ENTITIES_FIELD: [],
                            SCREENING_FIELD: {},
                        },
                    )
                )
        if new_samples:
            dataset.add_samples(new_samples)
            added_images = len(new_samples)

    dataset.save()
    return {
        "dataset": dataset_name,
        "total_samples": len(dataset),
        "added_images": added_images,
        "classes": cfg["classes"],
        "screening_fields": [f["key"] for f in cfg["screening_schema"]],
        "removed_classes_impact": removed_classes_impact,
        "removed_screening_impact": removed_screening_impact,
    }
