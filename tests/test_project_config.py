"""Tests for project.yaml (`mat-config`) and full COCO export (`mat-export` with `mat-project`)."""

from __future__ import annotations

import json
from pathlib import Path
import uuid

import fiftyone as fo
from PIL import Image
import pytest
import yaml

from multi_annotator_toolkit import (
    ENTITY_LIST_FIELD,
    SCREENING_FIELD,
    apply_project_config,
    export_project_coco,
    get_entity_fields,
    get_screening_schema,
    import_project_coco,
    list_jobs,
    set_sample_detections,
    set_sample_screening,
)


def _write_img(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 80), color=(90, 90, 90)).save(path)
    return path


def test_mat_config_create_update_impact_and_type_conflict(tmp_path):
    ds_name = f"mat_cfg_{uuid.uuid4().hex[:8]}"
    img_dir = tmp_path / "images"
    _write_img(img_dir / "a.png")
    _write_img(img_dir / "b.png")

    cfg_path = tmp_path / "project.yaml"
    cfg_v1 = {
        "dataset": ds_name,
        "images_dir": "images",
        "classes": ["crack", "spalling", "rust"],
        "screening_schema": [
            {"key": "usable", "label": "Usable", "type": "bool", "default": True},
            {"key": "gsd", "label": "GSD", "type": "number", "min": 0.0, "step": 0.1},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_v1), encoding="utf-8")

    try:
        # 1. Initial mat-config creates dataset & ingests 2 images
        res1 = apply_project_config(cfg_path, persistent=False)
        assert res1["total_samples"] == 2
        assert res1["added_images"] == 2
        assert res1["classes"] == ["crack", "spalling", "rust"]

        ds = fo.load_dataset(ds_name)
        s0 = ds.first()
        set_sample_detections(
            ds, s0.id, "alvin", [{"label": "rust", "bounding_box": [0.1, 0.1, 0.2, 0.2]}]
        )
        set_sample_screening(ds, s0.id, "alvin", {"usable": True, "gsd": 1.4})

        # 2. Add a 3rd image + remove 'rust' class and 'usable' screening field
        _write_img(img_dir / "c.png")
        cfg_v2 = {
            "dataset": ds_name,
            "images_dir": "images",
            "classes": ["crack", "spalling"],
            "screening_schema": [
                {"key": "gsd", "label": "GSD", "type": "number", "min": 0.0, "step": 0.1},
            ],
        }
        cfg_path.write_text(yaml.safe_dump(cfg_v2), encoding="utf-8")

        res2 = apply_project_config(cfg_path, persistent=False)
        assert res2["total_samples"] == 3
        assert res2["added_images"] == 1
        assert len(res2["removed_classes_impact"]) == 1
        assert res2["removed_classes_impact"][0]["class"] == "rust"
        assert res2["removed_classes_impact"][0]["impacted_instances"] == 1
        assert "rust" in res2["removed_classes_impact"][0]["undo_hint"]

        assert len(res2["removed_screening_impact"]) == 1
        assert res2["removed_screening_impact"][0]["key"] == "usable"
        assert res2["removed_screening_impact"][0]["impacted_samples"] == 1

        # Existing sample data is preserved untouched!
        assert ds[s0.id][SCREENING_FIELD]["alvin"]["usable"] is True
        assert ds[s0.id]["bbox_alvin"].detections[0].label == "rust"

        # 3. Hard-block real type conflict: changing 'gsd' from number -> bool while data exists
        cfg_conflict = {
            "dataset": ds_name,
            "images_dir": "images",
            "classes": ["crack", "spalling"],
            "screening_schema": [
                {"key": "gsd", "label": "GSD", "type": "bool"},
            ],
        }
        cfg_path.write_text(yaml.safe_dump(cfg_conflict), encoding="utf-8")
        with pytest.raises(ValueError, match="Type conflict"):
            apply_project_config(cfg_path, persistent=False)
    finally:
        if fo.dataset_exists(ds_name):
            fo.delete_dataset(ds_name)


def test_mat_export_includes_mat_project_alongside_coco(mini_dataset, tmp_path):
    out = export_project_coco(mini_dataset, tmp_path / "backup.json", verified_only=False)
    data = json.loads(out.read_text(encoding="utf-8"))

    assert set(data.keys()) == {"mat-project", "images", "annotations", "categories"}
    proj = data["mat-project"]
    assert proj["dataset"] == mini_dataset.name
    assert proj["classes"] == ["crack", "rebar", "spalling"]
    assert proj["entity_types"]["model_yolo"] == "model"
    assert proj["entity_types"]["alvin"] == "human"
    assert {"demo_screening", "demo_bbox", "demo_segm"}.issubset(set(proj["jobs"].keys()))
    assert len(proj["screening_schema"]) >= 4

    assert len(data["images"]) == 10
    assert "screening" in data["images"][0]
    assert "assigned_entities" in data["images"][0]
    tasks_present = {a["task"] for a in data["annotations"]}
    assert tasks_present == {"bbox", "segm"}

    # Verified-only export drops auto_unverified
    out_ver = export_project_coco(mini_dataset, tmp_path / "verified.json", verified_only=True)
    ver_data = json.loads(out_ver.read_text(encoding="utf-8"))
    assert all(a["status"] != "auto_unverified" for a in ver_data["annotations"])
    assert len(ver_data["annotations"]) < len(data["annotations"])


def test_mat_import_restore_and_idempotent_merge(mini_dataset, tmp_path):
    backup = export_project_coco(mini_dataset, tmp_path / "backup.json", verified_only=False)
    images_dir = Path(mini_dataset.first().filepath).parent.parent
    restored_name = f"mat_restored_{uuid.uuid4().hex[:8]}"

    try:
        # 1. Fresh restore into a brand-new dataset
        res = import_project_coco(
            restored_name, backup, images_dir, persistent=False
        )
        assert res["mode"] == "restore"
        assert res["added_images"] == len(mini_dataset)
        assert res["conflicts"] == []

        restored = fo.load_dataset(restored_name)
        assert len(restored) == len(mini_dataset)
        assert restored.default_classes == mini_dataset.default_classes
        assert len(get_screening_schema(restored)) == len(get_screening_schema(mini_dataset))
        assert {j["job_id"] for j in list_jobs(restored)} == {
            j["job_id"] for j in list_jobs(mini_dataset)
        }
        fields = get_entity_fields(restored)
        assert fields["bbox_model_yolo"]["entity_type"] == "model"
        assert fields["bbox_alvin"]["entity_type"] == "human"

        # 2. Re-importing the exact same backup is a clean no-op (shared-ancestor safe)
        res_same = import_project_coco(
            restored_name, backup, images_dir, on_conflict="fail", persistent=False
        )
        assert res_same["mode"] == "merge"
        assert res_same["added_images"] == 0
        assert res_same["added_entity_fields"] == 0
        assert res_same["unchanged_skipped"] > 0
        assert res_same["conflicts"] == []
    finally:
        if fo.dataset_exists(restored_name):
            fo.delete_dataset(restored_name)


def test_mat_import_disjoint_merge_and_conflict_policies(tmp_path):
    ds_a_name = f"mat_a_{uuid.uuid4().hex[:8]}"
    ds_b_name = f"mat_b_{uuid.uuid4().hex[:8]}"
    img_dir = tmp_path / "images"
    _write_img(img_dir / "img1.png")
    _write_img(img_dir / "img2.png")

    cfg_a = tmp_path / "proj_a.yaml"
    cfg_a.write_text(
        yaml.safe_dump(
            {
                "dataset": ds_a_name,
                "images_dir": "images",
                "classes": ["crack", "spalling"],
                "screening_schema": [
                    {"key": "usable", "label": "Usable", "type": "bool", "default": True}
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        apply_project_config(cfg_a, persistent=False)
        ds_a = fo.load_dataset(ds_a_name)
        s1_a = ds_a.match({"filepath": {"$regex": "img1.png$"}}).first()
        set_sample_detections(
            ds_a,
            s1_a.id,
            "alvin",
            [{"label": "crack", "bounding_box": [0.1, 0.1, 0.2, 0.2]}],
        )
        set_sample_screening(ds_a, s1_a.id, "alvin", {"usable": True})

        # Export A as shared ancestor, restore into B
        ancestor_json = export_project_coco(ds_a, tmp_path / "ancestor.json")
        import_project_coco(ds_b_name, ancestor_json, img_dir, persistent=False)
        ds_b = fo.load_dataset(ds_b_name)
        s1_b = ds_b.match({"filepath": {"$regex": "img1.png$"}}).first()

        # On B: add disjoint entity 'simon' on img1 AND add a brand-new img3
        _write_img(img_dir / "img3.png")
        s3_b = fo.Sample(
            filepath=str((img_dir / "img3.png").resolve()),
            **{ENTITY_LIST_FIELD: [], SCREENING_FIELD: {}},
        )
        ds_b.add_sample(s3_b)
        set_sample_detections(
            ds_b,
            s1_b.id,
            "simon",
            [{"label": "spalling", "bounding_box": [0.5, 0.5, 0.2, 0.2]}],
        )
        b_disjoint_json = export_project_coco(ds_b, tmp_path / "b_disjoint.json")

        # 1. Disjoint + shared-ancestor merge into A succeeds under on_conflict='fail'
        res_disjoint = import_project_coco(
            ds_a_name, b_disjoint_json, img_dir, on_conflict="fail", persistent=False
        )
        assert res_disjoint["added_images"] == 1
        assert res_disjoint["added_entity_fields"] == 1
        assert res_disjoint["conflicts"] == []
        ds_a.reload()
        assert len(ds_a) == 3
        assert ds_a[s1_a.id]["bbox_simon"].detections[0].label == "spalling"

        # 2. Now create a real conflict on B: alvin edits img1 box + screening flips usable -> False
        set_sample_detections(
            ds_b,
            s1_b.id,
            "alvin",
            [
                {"label": "crack", "bounding_box": [0.2, 0.2, 0.3, 0.3]},
                {"label": "spalling", "bounding_box": [0.6, 0.6, 0.1, 0.1]},
            ],
        )
        set_sample_screening(ds_b, s1_b.id, "alvin", {"usable": False})
        b_conflict_json = export_project_coco(ds_b, tmp_path / "b_conflict.json")

        # 2a. dry_run reports both conflicts without mutating A
        res_dry = import_project_coco(
            ds_a_name, b_conflict_json, img_dir, on_conflict="fail", dry_run=True
        )
        assert res_dry["dry_run"] is True
        assert len(res_dry["conflicts"]) == 2
        assert len(ds_a[s1_a.id]["bbox_alvin"].detections) == 1
        assert ds_a[s1_a.id][SCREENING_FIELD]["alvin"]["usable"] is True

        # 2b. on_conflict='fail' aborts with ValueError and leaves A untouched
        with pytest.raises(ValueError, match="conflict"):
            import_project_coco(
                ds_a_name, b_conflict_json, img_dir, on_conflict="fail"
            )
        assert len(ds_a[s1_a.id]["bbox_alvin"].detections) == 1

        # 2c. on_conflict='skip' keeps existing A values
        res_skip = import_project_coco(
            ds_a_name, b_conflict_json, img_dir, on_conflict="skip"
        )
        assert res_skip["skipped_conflicts"] == 2
        assert len(ds_a[s1_a.id]["bbox_alvin"].detections) == 1
        assert ds_a[s1_a.id][SCREENING_FIELD]["alvin"]["usable"] is True

        # 2d. on_conflict='keep-both' preserves alvin AND adds alvin_machine_b (bbox + screening)
        res_both = import_project_coco(
            ds_a_name,
            b_conflict_json,
            img_dir,
            on_conflict="keep-both",
            rename_suffix="machine_b",
        )
        assert res_both["kept_both_fields"] == 2
        ds_a.reload()
        assert len(ds_a[s1_a.id]["bbox_alvin"].detections) == 1
        assert len(ds_a[s1_a.id]["bbox_alvin_machine_b"].detections) == 2
        assert ds_a[s1_a.id][SCREENING_FIELD]["alvin"]["usable"] is True
        assert ds_a[s1_a.id][SCREENING_FIELD]["alvin_machine_b"]["usable"] is False
        assert "alvin_machine_b" in ds_a[s1_a.id][ENTITY_LIST_FIELD]

        # 2e. on_conflict='overwrite' replaces alvin and screening on A
        res_over = import_project_coco(
            ds_a_name, b_conflict_json, img_dir, on_conflict="overwrite"
        )
        assert res_over["overwritten_fields"] == 2
        ds_a.reload()
        assert len(ds_a[s1_a.id]["bbox_alvin"].detections) == 2
        assert ds_a[s1_a.id][SCREENING_FIELD]["alvin"]["usable"] is False
    finally:
        for name in (ds_a_name, ds_b_name):
            if fo.dataset_exists(name):
                fo.delete_dataset(name)
