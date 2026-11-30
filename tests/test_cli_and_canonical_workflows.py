"""Comprehensive CLI & workflow equivalence tests anchored to the canonical `mini_dataset`."""

from __future__ import annotations

import json
from pathlib import Path
import uuid

import fiftyone as fo
from PIL import Image
import pytest
import yaml

from multi_annotator_toolkit import (
    REVIEWS_FIELD,
    SCREENING_FIELD,
    analyze_screening,
    entity_field_name,
    export_project_coco,
    get_entity_fields,
    get_review_reasons,
    import_project_coco,
    list_jobs,
    list_sessions,
    run_kalos_analysis,
    save_sample_review,
    set_sample_detections,
    set_sample_polylines,
    set_sample_screening,
    set_screening_schema,
)
from multi_annotator_toolkit.annotator.auth import admin_cli_main
from multi_annotator_toolkit.annotator.server import main as annotate_main
from multi_annotator_toolkit.cli import (
    analyze_main,
    config_main,
    demo_main,
    export_main,
    import_main,
    load_coco_main,
)


def _sample_by_name(ds: fo.Dataset, filename: str) -> fo.Sample:
    for s in ds:
        if Path(s.filepath).name == filename:
            return s
    raise KeyError(filename)


# ---------------------------------------------------------------------------
# 1. mat-export & mat-import: Full Restore Equivalence & CLI Flags
# ---------------------------------------------------------------------------


def test_cli_export_and_import_full_equivalence_with_kalos(mini_dataset, tmp_path, run_cli):
    """`mat-export` -> `mat-import` restores samples, annotations, screening, reviews, sessions,
    jobs, and produces identical KαLOS α as the original canonical `mini_dataset`."""
    backup_json = tmp_path / "full_backup.json"
    out_exp = run_cli(
        export_main,
        ["mat-export", "--dataset", mini_dataset.name, "--out", str(backup_json)],
    )
    assert "Exported dataset" in out_exp
    assert backup_json.is_file()

    # Also verify --verified-only and --rater-keys CLI flags
    ver_json = tmp_path / "verified.json"
    run_cli(
        export_main,
        [
            "mat-export",
            "--dataset",
            mini_dataset.name,
            "--out",
            str(ver_json),
            "--verified-only",
            "--rater-keys",
        ],
    )
    ver_payload = json.loads(ver_json.read_text(encoding="utf-8"))
    assert all(a["status"] != "auto_unverified" for a in ver_payload["annotations"])
    assert all("rater_id" in a for a in ver_payload["annotations"])
    assert all("rater_list" in img for img in ver_payload["images"])

    # Missing dataset fails cleanly via SystemExit
    with pytest.raises(SystemExit):
        run_cli(
            export_main,
            ["mat-export", "--dataset", "mat_nonexistent_xyz", "--out", str(tmp_path / "x.json")],
        )

    # Restore via `mat-import` CLI into a fresh dataset
    restored_name = f"mat_restored_{uuid.uuid4().hex[:8]}"
    images_dir = Path(mini_dataset.first().filepath).parent.parent
    try:
        out_imp = run_cli(
            import_main,
            [
                "mat-import",
                "--dataset",
                restored_name,
                "--input",
                str(backup_json),
                "--images",
                str(images_dir),
            ],
        )
        assert "Restore into" in out_imp
        assert "conflicts=0" in out_imp

        restored = fo.load_dataset(restored_name)
        assert len(restored) == len(mini_dataset)
        assert restored.default_classes == mini_dataset.default_classes
        assert {j["job_id"] for j in list_jobs(restored)} == {
            j["job_id"] for j in list_jobs(mini_dataset)
        }
        assert {s["session_id"] for s in list_sessions(restored)} == {
            s["session_id"] for s in list_sessions(mini_dataset)
        }
        assert get_review_reasons(restored) == get_review_reasons(mini_dataset)

        # Generic future-proof completeness invariants:
        # 1) EVERY `mat_*` key in dataset.info (excluding ephemeral KαLOS caches) must survive round-trip
        orig_mat_info = {
            k: v for k, v in mini_dataset.info.items() if k.startswith("mat_")
        }
        rest_mat_info = {
            k: v for k, v in restored.info.items() if k.startswith("mat_")
        }
        assert set(orig_mat_info.keys()) <= set(rest_mat_info.keys()), (
            f"mat_* info keys lost during round-trip: "
            f"missing={set(orig_mat_info) - set(rest_mat_info)}"
        )
        for k in orig_mat_info:
            assert rest_mat_info[k] == orig_mat_info[k], f"dataset.info[{k!r}] diverged after round-trip"

        # 2) EVERY non-builtin MAT sample field (excluding intentionally unregistered raw fields)
        #    must survive round-trip with identical values on every image
        fo_builtins = {
            "id", "filepath", "metadata", "created_at", "last_modified_at", "coco_image_id"
        }
        unregistered_raw = {"rtdetr_preds", "sam_preds"}
        orig_mat_fields = set(mini_dataset.get_field_schema().keys()) - fo_builtins - unregistered_raw
        rest_mat_fields = set(restored.get_field_schema().keys()) - fo_builtins - unregistered_raw
        assert orig_mat_fields <= rest_mat_fields, (
            f"Sample fields dropped during round-trip: {orig_mat_fields - rest_mat_fields}"
        )
        label_fields = set(get_entity_fields(mini_dataset).keys())
        meta_fields = sorted(orig_mat_fields - label_fields)
        rest_by_name = {Path(s.filepath).name: s for s in restored}
        for orig_s in mini_dataset:
            fname = Path(orig_s.filepath).name
            rest_s = rest_by_name[fname]
            for mf in meta_fields:
                ov = orig_s[mf] or None
                rv = rest_s[mf] or None
                assert rv == ov, f"Sample {fname} field {mf!r} diverged: {rv!r} != {ov!r}"

        # Screening diagnostics match identically (excluding dataset-specific ObjectIds)
        def _strip_ids(attrs):
            return {
                k: {ak: av for ak, av in v.items() if ak != "disagreed_sample_ids"}
                for k, v in attrs.items()
            }

        assert _strip_ids(analyze_screening(restored)["attributes"]) == _strip_ids(
            analyze_screening(mini_dataset)["attributes"]
        )

        # KαLOS IAA matches identically on restored dataset
        k_orig = run_kalos_analysis(mini_dataset, task="bbox", entity_ids=["alvin", "simon", "theodore"])
        k_rest = run_kalos_analysis(restored, task="bbox", entity_ids=["alvin", "simon", "theodore"])
        assert k_orig["mean_alpha"] == pytest.approx(k_rest["mean_alpha"], abs=1e-4)
        assert k_orig["global_alpha"] == pytest.approx(k_rest["global_alpha"], abs=1e-4)

        # Idempotent re-import under default on_conflict='fail' succeeds with 0 conflicts
        out_idem = run_cli(
            import_main,
            [
                "mat-import",
                "--dataset",
                restored_name,
                "--input",
                str(backup_json),
                "--images",
                str(images_dir),
            ],
        )
        assert "Merge into" in out_idem
        assert "conflicts=0" in out_idem
        assert "added_images=0" in out_idem
    finally:
        if fo.dataset_exists(restored_name):
            fo.delete_dataset(restored_name)


# ---------------------------------------------------------------------------
# 2. mat-import Merge: Success & Failure Paths Across All Policies & Data Types
# ---------------------------------------------------------------------------


def test_import_merge_disjoint_and_all_conflict_policies(mini_fork_pair, tmp_path, run_cli):
    """Test both success and failure paths for fail, skip, overwrite, keep-both, and --dry-run
    across bbox, segm, screening, reviews, and new sessions on the canonical 10-image fork."""
    ds_a = mini_fork_pair["ds_a"]
    ds_b = mini_fork_pair["ds_b"]
    images_dir = mini_fork_pair["images_dir"]

    # --- A. Disjoint additions on ds_b (new image, new entity, new screener, new session, new review) ---
    new_img = images_dir / "train" / "scene_new.png"
    Image.new("RGB", (200, 150), color=(40, 80, 120)).save(new_img)
    s_new = fo.Sample(filepath=str(new_img))
    ds_b.add_sample(s_new)

    s1_b = _sample_by_name(ds_b, "scene_01.png")
    # New entity `new_rater` on existing image
    set_sample_detections(
        ds_b,
        s1_b.id,
        "new_rater",
        [{"label": "crack", "bounding_box": [0.2, 0.2, 0.3, 0.3], "status": "human"}],
    )
    # Same entity `alvin` in a DIFFERENT session (`s1`) -> NOT a conflict
    set_sample_detections(
        ds_b,
        s1_b.id,
        "alvin",
        [{"label": "spalling", "bounding_box": [0.1, 0.1, 0.2, 0.2], "status": "human"}],
        session_id="s1",
    )
    # New screener `dave` on existing image
    set_sample_screening(ds_b, s1_b.id, "dave", {"usable": True, "lighting": "day"})
    # New review key on existing image
    save_sample_review(ds_b, s1_b.id, "demo_bbox", "theodore", "admin", status="approved")

    disjoint_json = export_project_coco(ds_b, tmp_path / "disjoint.json")

    # Under on_conflict='fail', disjoint merge MUST SUCCEED with 0 conflicts
    res_ok = import_project_coco(ds_a.name, disjoint_json, images_dir, on_conflict="fail")
    assert res_ok["conflicts"] == []
    assert res_ok["added_images"] == 1
    assert len(ds_a) == 11
    s1_a = _sample_by_name(ds_a, "scene_01.png")
    assert "new_rater" in {m["entity_id"] for m in get_entity_fields(ds_a).values()}
    sess_field = entity_field_name("bbox", "alvin", "s1")
    assert s1_a.has_field(sess_field) and s1_a[sess_field] is not None
    assert "dave" in s1_a[SCREENING_FIELD]
    assert "demo_bbox:theodore" in s1_a[REVIEWS_FIELD]

    # --- B. Create diverged conflicts on ds_b across bbox, segm, screening, AND review ---
    set_sample_detections(
        ds_b,
        s1_b.id,
        "alvin",
        [{"label": "rebar", "bounding_box": [0.5, 0.5, 0.2, 0.2], "status": "human"}],
    )
    set_sample_polylines(
        ds_b,
        s1_b.id,
        "alvin",
        [{"label": "rebar", "points": [[[0.5, 0.5], [0.7, 0.5], [0.7, 0.7], [0.5, 0.7]]]}],
    )
    set_sample_screening(ds_b, s1_b.id, "alvin", {"usable": False, "lighting": "night"})
    save_sample_review(
        ds_b, s1_b.id, "demo_bbox", "alvin", "admin", status="rejected", comment="Diverged"
    )
    # Also add one brand-new non-conflicting screener `extra_scr` to verify `skip` still imports it
    set_sample_screening(ds_b, s1_b.id, "extra_scr", {"usable": True, "lighting": "day"})

    conflict_json = export_project_coco(ds_b, tmp_path / "conflict.json")

    # 1) --dry-run via CLI reports all 4 conflicts without modifying ds_a
    out_dry = run_cli(
        import_main,
        [
            "mat-import",
            "--dataset",
            ds_a.name,
            "--input",
            str(conflict_json),
            "--images",
            str(images_dir),
            "--dry-run",
        ],
    )
    assert "[DRY RUN]" in out_dry
    assert "conflicts=4" in out_dry
    assert "extra_scr" not in _sample_by_name(ds_a, "scene_01.png")[SCREENING_FIELD]

    # 2) on_conflict='fail' MUST FAIL and leave ds_a untouched
    with pytest.raises(ValueError, match="conflict"):
        import_project_coco(ds_a.name, conflict_json, images_dir, on_conflict="fail")
    assert "extra_scr" not in _sample_by_name(ds_a, "scene_01.png")[SCREENING_FIELD]

    # 3) on_conflict='keep-both' without rename_suffix MUST FAIL
    with pytest.raises(ValueError, match="--rename-suffix"):
        import_project_coco(ds_a.name, conflict_json, images_dir, on_conflict="keep-both")

    # 4) on_conflict='skip' keeps existing conflicts AND imports non-conflicting `extra_scr`
    res_skip = import_project_coco(ds_a.name, conflict_json, images_dir, on_conflict="skip")
    assert res_skip["skipped_conflicts"] == 4
    s1_a = _sample_by_name(ds_a, "scene_01.png")
    assert "extra_scr" in s1_a[SCREENING_FIELD]
    assert s1_a[SCREENING_FIELD]["alvin"]["usable"] is True  # existing kept
    assert s1_a[REVIEWS_FIELD]["demo_bbox:alvin"]["status"] == "approved"  # existing kept

    # 5) on_conflict='keep-both' with --rename-suffix keeps original AND imports suffixed copy
    res_both = import_project_coco(
        ds_a.name, conflict_json, images_dir, on_conflict="keep-both", rename_suffix="forkb"
    )
    assert res_both["kept_both_fields"] == 4
    s1_a = _sample_by_name(ds_a, "scene_01.png")
    assert s1_a["bbox_alvin_forkb"].detections[0].label == "rebar"
    assert s1_a["segm_alvin_forkb"].polylines[0].label == "rebar"
    assert s1_a[SCREENING_FIELD]["alvin_forkb"]["usable"] is False
    assert s1_a[REVIEWS_FIELD]["demo_bbox:alvin_forkb"]["status"] == "rejected"

    # 6) on_conflict='overwrite' replaces existing conflicts while keeping untouched `extra_scr`
    res_over = import_project_coco(ds_a.name, conflict_json, images_dir, on_conflict="overwrite")
    assert res_over["overwritten_fields"] == 4
    s1_a = _sample_by_name(ds_a, "scene_01.png")
    assert s1_a["bbox_alvin"].detections[0].label == "rebar"
    assert s1_a["segm_alvin"].polylines[0].label == "rebar"
    assert s1_a[SCREENING_FIELD]["alvin"]["usable"] is False
    assert s1_a[REVIEWS_FIELD]["demo_bbox:alvin"]["status"] == "rejected"
    assert "extra_scr" in s1_a[SCREENING_FIELD]


def test_import_sessions_and_fail_fast_errors(mini_session_dataset, tmp_path):
    """Verify multi-session round-trip & conflict isolation plus fail-fast validation errors."""
    images_dir = Path(mini_session_dataset.first().filepath).parent
    sess_json = export_project_coco(mini_session_dataset, tmp_path / "sess_backup.json")

    clone_name = f"mat_sess_clone_{uuid.uuid4().hex[:8]}"
    try:
        res = import_project_coco(clone_name, sess_json, images_dir, persistent=False)
        assert res["mode"] == "restore"
        clone = fo.load_dataset(clone_name)
        assert len(clone) == len(mini_session_dataset)

        # Mutate ONLY session '2' for alvin in clone -> session '1' stays unchanged
        s0 = clone.first()
        set_sample_detections(
            clone,
            s0.id,
            "alvin",
            [{"label": "rebar", "bounding_box": [0.4, 0.4, 0.2, 0.2], "status": "human"}],
            session_id="2",
        )
        # Add brand-new session '3' for alvin -> should NOT conflict
        set_sample_detections(
            clone,
            s0.id,
            "alvin",
            [{"label": "crack", "bounding_box": [0.1, 0.1, 0.2, 0.2], "status": "human"}],
            session_id="3",
        )
        mod_json = export_project_coco(clone, tmp_path / "sess_mod.json")

        # Merging back into mini_session_dataset with fail -> exactly 1 conflict (session '2')
        dry = import_project_coco(
            mini_session_dataset.name, mod_json, images_dir, dry_run=True
        )
        assert len(dry["conflicts"]) == 1
        assert dry["conflicts"][0]["session_id"] == "2"

        # Fail-fast: plain COCO without mat-project
        plain = json.loads(sess_json.read_text(encoding="utf-8"))
        del plain["mat-project"]
        plain_path = tmp_path / "plain.json"
        plain_path.write_text(json.dumps(plain), encoding="utf-8")
        with pytest.raises(ValueError, match="mat-project"):
            import_project_coco(clone_name, plain_path, images_dir)

        # Fail-fast: screening schema type mismatch
        set_screening_schema(clone, [{"key": "usable", "label": "Usable", "type": "bool"}])
        bad_payload = json.loads(sess_json.read_text(encoding="utf-8"))
        bad_payload["mat-project"]["screening_schema"] = [
            {"key": "usable", "label": "Usable", "type": "choice", "options": ["yes", "no"]}
        ]
        bad_path = tmp_path / "bad_schema.json"
        bad_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="type conflict"):
            import_project_coco(clone_name, bad_path, images_dir)
    finally:
        if fo.dataset_exists(clone_name):
            fo.delete_dataset(clone_name)


# ---------------------------------------------------------------------------
# 3. mat-load-coco + RegisterEntityField Equivalence with Canonical mini_dataset
# ---------------------------------------------------------------------------


def test_cli_load_coco_and_register_entity_equivalence(
    mini_export, mat_plugin, make_operator_ctx, tmp_path, run_cli
):
    """Strip `mat-project`, load via `mat-load-coco` CLI (--tasks, --reset), and verify
    identical KαLOS α vs `mini_dataset` — including registering a native FiftyOne field."""
    orig_ds = mini_export["dataset"]
    plain_payload = json.loads(mini_export["json_path"].read_text(encoding="utf-8"))
    del plain_payload["mat-project"]
    plain_coco = tmp_path / "plain_coco.json"
    plain_coco.write_text(json.dumps(plain_payload), encoding="utf-8")

    ds_name = f"mat_coco_eq_{uuid.uuid4().hex[:8]}"
    try:
        # 1) Load bbox-only via CLI
        out1 = run_cli(
            load_coco_main,
            [
                "mat-load-coco",
                "--dataset",
                ds_name,
                "--labels",
                str(plain_coco),
                "--images",
                str(mini_export["images_dir"]),
                "--tasks",
                "bbox",
            ],
        )
        assert "Imported 10 samples" in out1
        ds = fo.load_dataset(ds_name)
        assert not get_entity_fields(ds, task="segm")
        assert get_entity_fields(ds, task="bbox")

        # 2) Reload with --reset and both tasks
        run_cli(
            load_coco_main,
            [
                "mat-load-coco",
                "--dataset",
                ds_name,
                "--labels",
                str(plain_coco),
                "--images",
                str(mini_export["images_dir"]),
                "--tasks",
                "bbox",
                "segm",
                "--reset",
            ],
        )
        ds = fo.load_dataset(ds_name)
        assert len(ds) == 10
        assert get_entity_fields(ds, task="segm")

        # KαLOS α matches the canonical mini_dataset identically
        k_orig = run_kalos_analysis(orig_ds, task="bbox", entity_ids=["alvin", "simon", "theodore"])
        k_coco = run_kalos_analysis(ds, task="bbox", entity_ids=["alvin", "simon", "theodore"])
        assert k_coco["mean_alpha"] == pytest.approx(k_orig["mean_alpha"], abs=1e-4)

        # Copy unregistered `rtdetr_preds` from canonical dataset and register via plugin operator
        orig_by_name = {Path(s.filepath).name: s for s in orig_ds}
        for s in ds:
            src = orig_by_name[Path(s.filepath).name]
            if src.has_field("rtdetr_preds") and src["rtdetr_preds"] is not None:
                s["rtdetr_preds"] = src["rtdetr_preds"].copy()
                s.save()

        reg_op = mat_plugin.RegisterEntityField()
        res = reg_op.execute(
            make_operator_ctx(
                ds,
                params={"field_name": "rtdetr_preds", "entity_type": "model", "entity_id": "rtdetr_v2"},
            )
        )
        assert res["task"] == "bbox"
        assert res["entity_id"] == "rtdetr_v2"
        assert res["samples_updated"] == 4
        assert "rtdetr_preds" in get_entity_fields(ds, task="bbox")
    finally:
        if fo.dataset_exists(ds_name):
            fo.delete_dataset(ds_name)


# ---------------------------------------------------------------------------
# 4. mat-config, mat-demo, mat-admin, mat-analyze, mat-annotate CLI Tests
# ---------------------------------------------------------------------------


def test_cli_config_nested_folders_flags_and_review_reasons(mini_export, tmp_path, run_cli):
    """`mat-config` scans nested folders (`train/` + `test/`), supports --no-images, --reset,
    custom review_reasons, and impact notices."""
    ds_name = f"mat_cfg_cli_{uuid.uuid4().hex[:8]}"
    cfg_path = tmp_path / "project.yaml"
    cfg_data = {
        "dataset": ds_name,
        "images_dir": str(mini_export["images_dir"]),
        "classes": ["crack", "rebar", "spalling"],
        "screening_schema": [{"key": "usable", "label": "Usable?", "type": "bool"}],
        "review_reasons": {
            "instance": ["Wrong class", "Too tight"],
            "image": ["Missed defect"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    try:
        # 1) --no-images creates empty dataset with schema + custom review_reasons
        out0 = run_cli(config_main, ["mat-config", "--config", str(cfg_path), "--no-images"])
        assert "total_samples=0" in out0
        ds = fo.load_dataset(ds_name)
        assert get_review_reasons(ds)["instance"] == ["Wrong class", "Too tight"]

        # 2) Sync scans nested train/ + test/ folders (all 10 images)
        out1 = run_cli(config_main, ["mat-config", "--config", str(cfg_path)])
        assert "total_samples=10" in out1
        assert "added_images=10" in out1

        # 3) --reset recreates cleanly
        out2 = run_cli(config_main, ["mat-config", "--config", str(cfg_path), "--reset"])
        assert "total_samples=10" in out2

        # 4) Fail-fast error cases: missing YAML, missing dataset key, missing images_dir
        with pytest.raises(FileNotFoundError):
            run_cli(config_main, ["mat-config", "--config", str(tmp_path / "nope.yaml")])

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(yaml.safe_dump({"classes": ["crack"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="dataset"):
            run_cli(config_main, ["mat-config", "--config", str(bad_yaml)])

        missing_dir_yaml = tmp_path / "missing_dir.yaml"
        missing_dir_yaml.write_text(
            yaml.safe_dump({"dataset": ds_name, "images_dir": "does_not_exist"}),
            encoding="utf-8",
        )
        with pytest.raises(FileNotFoundError, match="images_dir"):
            run_cli(config_main, ["mat-config", "--config", str(missing_dir_yaml)])
    finally:
        if fo.dataset_exists(ds_name):
            fo.delete_dataset(ds_name)


def test_cli_admin_demo_analyze_and_annotate(mini_dataset, tmp_path, monkeypatch, run_cli):
    """Verify CLI entrypoints for mat-admin, mat-demo, mat-analyze, and mat-annotate."""
    # --- mat-admin ---
    users_db = tmp_path / "users.db"
    out_c = run_cli(
        admin_cli_main,
        [
            "mat-admin",
            "--users-db",
            str(users_db),
            "create-user",
            "--username",
            "admin",
            "--password",
            "secret",
            "--role",
            "admin",
        ],
    )
    assert "Created admin user 'admin'" in out_c
    out_l = run_cli(admin_cli_main, ["mat-admin", "--users-db", str(users_db), "list-users"])
    assert "admin" in out_l and "active" in out_l

    # Duplicate user fails fast
    with pytest.raises(ValueError):
        run_cli(
            admin_cli_main,
            [
                "mat-admin",
                "--users-db",
                str(users_db),
                "create-user",
                "--username",
                "admin",
                "--password",
                "secret",
            ],
        )

    # --- mat-demo (default + --launch mocked) ---
    launched = []

    class _FakeSession:
        def wait(self, wait=3):
            assert wait < 0, "FiftyOne CLI should use wait(-1) so browser refreshes don't kill the server"

        def close(self):
            launched.append("closed")

    monkeypatch.setattr(fo, "launch_app", lambda ds, **kw: (launched.append((ds.name, kw)) or _FakeSession()))
    demo_name = f"mat_demo_cli_{uuid.uuid4().hex[:8]}"
    try:
        out_d = run_cli(demo_main, ["mat-demo", "--dataset", demo_name, "--launch", "--remote"])
        assert "10 images" in out_d
        assert launched and launched[0][0] == demo_name and launched[0][1]["remote"] is True
    finally:
        if fo.dataset_exists(demo_name):
            fo.delete_dataset(demo_name)

    # --- mat-analyze ---
    with pytest.raises(SystemExit):
        run_cli(analyze_main, ["mat-analyze", "--dataset", "mat_does_not_exist_xyz"])

    launched.clear()
    run_cli(
        analyze_main,
        ["mat-analyze", "--dataset", mini_dataset.name, "--port", "5159", "--remote"],
    )
    assert launched[0][0] == mini_dataset.name
    assert launched[0][1]["port"] == 5159
    assert launched[0][1]["remote"] is True

    # --- mat-annotate ---
    with pytest.raises(SystemExit):
        run_cli(annotate_main, ["mat-annotate", "--dataset", "mat_does_not_exist_xyz"])

    uv_calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: uv_calls.append((app, kw)))
    empty_db = tmp_path / "empty_users.db"
    out_a = run_cli(
        annotate_main,
        [
            "mat-annotate",
            "--dataset",
            mini_dataset.name,
            "--users-db",
            str(empty_db),
            "--port",
            "8089",
            "--secure-cookie",
        ],
    )
    assert "No users exist yet" in out_a
    assert uv_calls and uv_calls[0][1]["port"] == 8089
