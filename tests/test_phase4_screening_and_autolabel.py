"""Tests for Quality Screening diagnostics/export and Native FiftyOne Auto-Labeling
anchored directly to the canonical 10-image `mini_dataset`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import fiftyone as fo
import pytest

from multi_annotator_toolkit import (
    analyze_screening,
    create_job,
    export_screening_tables,
    get_entity_fields,
    get_or_create_dataset,
    register_existing_field,
    run_kalos_analysis,
)
from multi_annotator_toolkit.annotator.auth import UserStore
from multi_annotator_toolkit.annotator.server import create_app


def test_screening_diagnostics_and_plugin_operator_on_canonical_dataset(
    mini_dataset, mat_plugin, make_operator_ctx, tmp_path
):
    """Run Quality Screening diagnostics (0/1/2/3 screeners, pairwise overlap, coverage),
    interactive panel views + click-to-filter, and `ExportScreeningReport` on `mini_dataset`."""
    # Canonical dataset has: 4 images with 3 screeners (alvin/simon/theodore),
    # 2 images with 2 screeners, 2 singletons (1 screener), and 2 unscreened (0 screeners).
    report = analyze_screening(mini_dataset)
    assert report["total_images"] == 10
    assert report["screened_images"] == 8
    assert report["unscreened_images"] == 2
    assert set(report["entities"].keys()) == {"alvin", "simon", "theodore"}
    assert {k: len(v) for k, v in report["coverage_sample_ids"].items()} == {
        "0": 2,
        "1": 2,
        "2": 2,
        "3": 4,
    }

    disagreed_names = {Path(mini_dataset[sid].filepath).name for sid in report["disagreed_sample_ids"]}
    assert {"scene_03.png", "scene_04.png", "scene_06_empty.png"} <= disagreed_names

    # Pairwise overlap: alvin & simon share 5 images; simon & theodore share 5 images
    ov_all = report["pairwise_overlap"]["__all__"]
    assert ov_all["alvin"]["simon"]["shared_images"] == 5
    assert ov_all["simon"]["theodore"]["shared_images"] == 5
    assert ov_all["alvin"]["theodore"]["shared_images"] == 4
    ov_usable = report["pairwise_overlap"]["usable"]
    assert ov_usable["simon"]["theodore"]["disagreed_images"] == 1  # scene_06_empty.png

    usable_stats = report["attributes"]["usable"]
    assert usable_stats["screened_images"] == 8
    assert usable_stats["multi_screened_images"] == 6
    assert usable_stats["exact_agreement"] == round(4 / 6, 4)
    assert usable_stats["krippendorff_alpha"] is not None

    # Interactive ScreeningPanel views + click-to-filter (separate from KaLOSPanel)
    panel = mat_plugin.ScreeningPanel()
    for mode, plot_name in (
        ("screening_attrs", "screening_attrs_plot"),
        ("screening_overlap", "screening_overlap_plot"),
        ("screening_coverage", "screening_coverage_plot"),
    ):
        ctx = make_operator_ctx(mini_dataset)
        ctx.panel.state.view_mode = mode
        rendered = panel.render(ctx)
        assert plot_name in rendered.type.properties

    # Click-to-filter: attribute bar -> disagreed images for `usable` (2 images)
    ctx_attr = make_operator_ctx(mini_dataset, params={"x": "usable"})
    ctx_attr.panel.state.view_mode = "screening_attrs"
    panel.on_plot_click(ctx_attr)
    assert len(ctx_attr.ops.calls[-1][1]["view"]) == 2

    # Click-to-filter: overlap cell (simon, theodore) on `usable` -> 1 disagreed image
    ctx_ov = make_operator_ctx(mini_dataset, params={"x": "simon", "y": "theodore"})
    ctx_ov.panel.state.view_mode = "screening_overlap"
    ctx_ov.panel.state.screening_attr_scope = "usable"
    panel.on_plot_click(ctx_ov)
    assert len(ctx_ov.ops.calls[-1][1]["view"]) == 1

    # Click-to-filter: diagonal cell (theodore, theodore) -> all 6 images screened by theodore
    ctx_diag = make_operator_ctx(mini_dataset, params={"x": "theodore", "y": "theodore"})
    ctx_diag.panel.state.view_mode = "screening_overlap"
    panel.on_plot_click(ctx_diag)
    assert len(ctx_diag.ops.calls[-1][1]["view"]) == 6

    # Click-to-filter: coverage bar `1 (Singleton)` -> 2 singleton images
    ctx_cov = make_operator_ctx(mini_dataset, params={"x": "1 (Singleton)"})
    ctx_cov.panel.state.view_mode = "screening_coverage"
    panel.on_plot_click(ctx_cov)
    assert len(ctx_cov.ops.calls[-1][1]["view"]) == 2

    # Export-only operator `ExportScreeningReport`
    exp_op = mat_plugin.ExportScreeningReport()
    exp_in = exp_op.resolve_input(make_operator_ctx(mini_dataset))
    assert "output_dir" in exp_in.type.properties
    out_dir = tmp_path / "screening_out"
    res_exp = exp_op.execute(
        make_operator_ctx(mini_dataset, params={"output_dir": str(out_dir)})
    )
    assert res_exp["screened_images"] == 8
    long_rows = list(csv.DictReader((out_dir / "screening_long.csv").open(encoding="utf-8")))
    assert len(long_rows) == 4 * 3 + 2 * 2 + 2 * 1  # 18 (image, screener) rows
    cons_rows = list(csv.DictReader((out_dir / "screening_consensus.csv").open(encoding="utf-8")))
    assert len(cons_rows) == 10
    assert sum(1 for r in cons_rows if r["has_disagreement"] == "True") == report["disagreed_images"]
    loaded_json = json.loads((out_dir / "screening_summary.json").read_text(encoding="utf-8"))
    assert loaded_json["disagreed_images"] == report["disagreed_images"]


def test_register_existing_field_and_autolabel_api_on_canonical_dataset(mini_dataset, tmp_path):
    """Adopt the canonical dataset's unregistered `rtdetr_preds` & `sam_preds` fields
    and verify on-demand Auto-Label API + access control."""
    # Before registration, rtdetr_preds and sam_preds exist on test/ samples but are NOT registered
    fields_before = get_entity_fields(mini_dataset)
    assert "rtdetr_preds" not in fields_before
    assert "sam_preds" not in fields_before

    # Register both native FiftyOne fields
    res_det = register_existing_field(
        mini_dataset, "rtdetr_preds", entity_id="rtdetr_v2", entity_type="model"
    )
    assert res_det["task"] == "bbox"
    assert res_det["samples_updated"] == 4
    assert res_det["labels_stamped"] > 0

    res_seg = register_existing_field(
        mini_dataset, "sam_preds", entity_id="sam2", entity_type="model"
    )
    assert res_seg["task"] == "segm"
    assert res_seg["samples_updated"] == 4

    # Verify provenance was stamped on test_01.png
    test_sample = next(s for s in mini_dataset if Path(s.filepath).name == "test_01.png")
    det = test_sample["rtdetr_preds"].detections[0]
    assert det.get_attribute_value("status") == "auto_unverified"
    assert det.get_attribute_value("model_name") == "rtdetr_v2"
    assert det.get_attribute_value("entity_id") == "rtdetr_v2"

    # Spin up Annotator API with a job allowing ONLY rtdetr_v2 on test_01.png
    db_path = tmp_path / "users.db"
    store = UserStore(db_path)
    store.create_user("tester", "testpass", role="annotator")
    job = create_job(
        mini_dataset.select([test_sample.id]),
        name="Test Auto-Label Job",
        task_type="bbox",
        entity_ids=["tester"],
        autolabel_models=["rtdetr_v2"],
    )

    app = create_app(mini_dataset, store)
    with TestClient(app) as client:
        assert (
            client.post("/api/auth/login", json={"username": "tester", "password": "testpass"}).status_code
            == 200
        )

        # Approved model succeeds
        ok_res = client.post(
            f"/api/jobs/{job['job_id']}/samples/{test_sample.id}/autolabel",
            json={"model_entity_id": "rtdetr_v2"},
        )
        assert ok_res.status_code == 200
        items = ok_res.json()["items"]
        assert len(items) >= 1
        assert items[0]["status"] == "auto_unverified"
        assert items[0]["model_name"] == "rtdetr_v2"

        # Unapproved model (even though registered!) is blocked (403)
        denied = client.post(
            f"/api/jobs/{job['job_id']}/samples/{test_sample.id}/autolabel",
            json={"model_entity_id": "model_yolo"},
        )
        assert denied.status_code == 403

        # Segm auto-label loading (`sam2` -> polylines) + image with 0 predictions
        seg_job = create_job(
            mini_dataset.select([test_sample.id, mini_dataset.first().id]),
            name="Test Segm Auto-Label Job",
            task_type="segm",
            entity_ids=["tester"],
            autolabel_models=["sam2"],
        )
        seg_res = client.post(
            f"/api/jobs/{seg_job['job_id']}/samples/{test_sample.id}/autolabel",
            json={"model_entity_id": "sam2"},
        )
        assert seg_res.status_code == 200
        assert len(seg_res.json()["items"]) >= 1
        assert "points" in seg_res.json()["items"][0]

        # train/ image has no sam_preds -> returns empty list cleanly
        empty_res = client.post(
            f"/api/jobs/{seg_job['job_id']}/samples/{mini_dataset.first().id}/autolabel",
            json={"model_entity_id": "sam2"},
        )
        assert empty_res.status_code == 200
        assert empty_res.json()["items"] == []

        # Resized thumbnail endpoint returns tiny JPEG with cache header
        th = client.get(f"/api/samples/{test_sample.id}/image?thumb=160")
        assert th.status_code == 200
        assert th.headers.get("content-type") == "image/jpeg"
        assert "max-age=" in (th.headers.get("cache-control") or "")

        # RBAC & static asset checks
        assert client.get("/api/admin/jobs").status_code == 403  # annotator cannot access admin
        for static_path in ("/", "/static/app.js", "/static/admin.js", "/static/canvas.js"):
            r = client.get(static_path)
            assert r.status_code == 200
            assert r.headers.get("cache-control") == "no-store"

        # Disabled user cannot log in (401); unauthenticated request gets 401
        store.update_user("tester", active=False)
        client.post("/api/auth/logout")
        assert client.get("/api/jobs").status_code == 401
        assert (
            client.post("/api/auth/login", json={"username": "tester", "password": "testpass"}).status_code
            == 401
        )


def test_plugin_resolve_input_and_edge_failure_cases(
    mini_dataset, mat_plugin, make_operator_ctx
):
    """Verify `RegisterEntityField` resolve_input/failure/re-register + KαLOS with registered model,
    and `ScreeningDiagnostics` edge case on an unscreened dataset."""
    reg_op = mat_plugin.RegisterEntityField()
    reg_in = reg_op.resolve_input(make_operator_ctx(mini_dataset))
    assert "field_name" in reg_in.type.properties

    # Failure cases: unknown field & non-label field
    with pytest.raises((ValueError, KeyError)):
        register_existing_field(mini_dataset, "nonexistent_field")
    with pytest.raises(ValueError):
        register_existing_field(mini_dataset, "filepath")

    # Register & re-register idempotently, then include in KαLOS
    r1 = register_existing_field(mini_dataset, "rtdetr_preds", entity_id="rtdetr_v2", entity_type="model")
    r2 = register_existing_field(mini_dataset, "rtdetr_preds", entity_id="rtdetr_v2", entity_type="model")
    assert r1["entity_id"] == r2["entity_id"] == "rtdetr_v2"
    kalos_res = run_kalos_analysis(
        mini_dataset,
        task="bbox",
        entity_ids=["alvin", "simon", "rtdetr_v2"],
        included_statuses=["human", "auto_accepted", "auto_edited", "auto_unverified"],
    )
    assert kalos_res["mean_alpha"] is not None

    # Empty/unscreened dataset edge case for ExportScreeningReport & panel views
    empty_name = f"mat_empty_scr_{uuid.uuid4().hex[:8]}"
    try:
        empty_ds = get_or_create_dataset(empty_name, persistent=False)
        panel = mat_plugin.ScreeningPanel()
        for mode in ("screening_attrs", "screening_overlap", "screening_coverage"):
            ctx = make_operator_ctx(empty_ds)
            ctx.panel.state.view_mode = mode
            assert panel.render(ctx) is not None
    finally:
        if fo.dataset_exists(empty_name):
            fo.delete_dataset(empty_name)
