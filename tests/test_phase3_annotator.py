"""Phase 3 tests: Auth, UserStore, Jobs/Triage schema, and FastAPI Annotator UI."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from multi_annotator_toolkit.annotator.auth import (
    UserStore,
    sign_session_token,
    verify_session_token,
)
from multi_annotator_toolkit.annotator.server import create_app
from multi_annotator_toolkit.jobs import (
    get_screening_schema,
    set_screening_schema,
    validate_screening_schema,
)


def test_user_store_and_signed_cookies(tmp_path):
    store = UserStore(tmp_path / "users.db")
    admin = store.create_user("admin", "secret123", role="admin")
    assert admin["role"] == "admin"
    assert store.authenticate("admin", "secret123") is not None
    assert store.authenticate("admin", "wrong") is None

    with pytest.raises(ValueError, match="already exists"):
        store.create_user("admin", "otherpass", role="annotator")

    store.update_user("admin", active=False)
    assert store.authenticate("admin", "secret123") is None
    store.update_user("admin", active=True, password="newpassword")
    assert store.authenticate("admin", "newpassword") is not None

    secret = store.get_cookie_secret()
    tok = sign_session_token("admin", "admin", secret)
    assert verify_session_token(tok, secret) == {"username": "admin", "role": "admin"}
    assert verify_session_token(tok + "tampered", secret) is None


def test_screening_schema_validation_fail_fast(mini_dataset):
    valid = [
        {"key": "usable", "label": "Usable", "type": "bool", "default": True},
        {"key": "lighting", "label": "Lighting", "type": "choice", "options": ["good", "dark"]},
        {"key": "issues", "label": "Issues", "type": "multi_choice", "options": ["glare", "blur"]},
        {"key": "gsd", "label": "GSD", "type": "number", "min": 0.0, "step": 0.1},
    ]
    saved = set_screening_schema(mini_dataset, valid)
    assert len(saved) == 4
    assert get_screening_schema(mini_dataset)[1]["key"] == "lighting"

    with pytest.raises(ValueError, match="Invalid screening field type"):
        validate_screening_schema([{"key": "x", "type": "invalid"}])
    with pytest.raises(ValueError, match="options"):
        validate_screening_schema([{"key": "x", "type": "choice", "options": ["only_one"]}])


def test_annotator_api_end_to_end(mini_dataset, tmp_path):
    store = UserStore(tmp_path / "users.db")
    store.create_user("admin", "adminpass", role="admin")
    app = create_app(mini_dataset, store)
    client = TestClient(app)

    # 1. Unauthenticated blocked
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/").status_code == 200

    # 2. Admin login + create annotator accounts + update triage schema + create job
    assert (
        client.post("/api/auth/login", json={"username": "admin", "password": "adminpass"}).status_code
        == 200
    )
    assert (
        client.post(
            "/api/admin/users",
            json={"username": "dave", "password": "davepass", "role": "annotator"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/admin/users",
            json={"username": "simon", "password": "simonpass", "role": "annotator"},
        ).status_code
        == 200
    )
    users_res = client.get("/api/admin/users").json()["users"]
    assert {u["username"] for u in users_res} == {"admin", "dave", "simon"}

    jobs_res = client.get("/api/admin/jobs").json()["jobs"]
    assert {j["job_id"] for j in jobs_res} >= {"demo_screening", "demo_bbox", "demo_segm"}

    # Admin can read active project schema (read-only) and native FiftyOne sample tags
    schema_res = client.get("/api/admin/schema")
    assert schema_res.status_code == 200
    assert "classes" in schema_res.json()
    assert "screening_schema" in schema_res.json()

    tags_res = client.get("/api/admin/tags").json()
    assert tags_res["total_samples"] == 10
    tag_names = {t["tag"] for t in tags_res["tags"]}
    assert "split:train" in tag_names
    assert not any(t.startswith("job:") for t in tag_names)

    # 3. Switch to operator `dave`
    client.post("/api/auth/logout")
    assert (
        client.post("/api/auth/login", json={"username": "dave", "password": "davepass"}).status_code
        == 200
    )
    # Operator cannot access admin endpoints
    assert client.get("/api/admin/users").status_code == 403

    my_jobs = client.get("/api/jobs").json()["jobs"]
    assert {j["job_id"] for j in my_jobs} == {"demo_screening", "demo_bbox", "demo_segm"}

    # 4. Image Screening workflow
    screening_samples = client.get("/api/jobs/demo_screening/samples").json()["samples"]
    s0 = screening_samples[0]["id"]
    assert client.get(f"/api/samples/{s0}/image").status_code == 200
    # Incomplete screening cannot be marked complete (fail-fast 400)
    bad_scr = client.put(
        f"/api/jobs/demo_screening/samples/{s0}/screening",
        json={"values": {"usable": True, "blurry": False}, "completed": True},
    )
    assert bad_scr.status_code == 400
    assert "Image Quality" in bad_scr.json()["detail"]
    # Direct /complete=True without required screening values is also blocked
    assert (
        client.put(
            f"/api/jobs/demo_screening/samples/{s0}/complete",
            json={"completed": True},
        ).status_code
        == 400
    )
    # Complete screening succeeds
    assert (
        client.put(
            f"/api/jobs/demo_screening/samples/{s0}/screening",
            json={"values": {"usable": True, "blurry": False, "quality": "good", "gsd": 1.5}, "completed": True},
        ).status_code
        == 200
    )
    updated_screening = client.get(f"/api/jobs/demo_screening/samples/{s0}").json()
    assert updated_screening["completed"] is True
    assert updated_screening["screening"]["gsd"] == pytest.approx(1.5)
    # Reopen (mark incomplete) preserves saved values and moves back to pending
    assert (
        client.put(
            f"/api/jobs/demo_screening/samples/{s0}/complete",
            json={"completed": False},
        ).status_code
        == 200
    )
    reopened = client.get(f"/api/jobs/demo_screening/samples/{s0}").json()
    assert reopened["completed"] is False
    assert reopened["screening"]["quality"] == "good"
    assert reopened["screening"]["gsd"] == pytest.approx(1.5)
    # Re-completing works once values are already saved
    assert (
        client.put(
            f"/api/jobs/demo_screening/samples/{s0}/complete",
            json={"completed": True},
        ).status_code
        == 200
    )

    # 5. BBox workflow — strictly isolated to `dave` (starts with 0 items, does not see alvin's)
    bbox_work = client.get(f"/api/jobs/demo_bbox/samples/{s0}").json()
    assert bbox_work["items"] == []
    assert bbox_work["completed"] is False

    # Save an auto_unverified box -> completion must be blocked (400)
    assert (
        client.put(
            f"/api/jobs/demo_bbox/samples/{s0}/annotations",
            json={
                "items": [
                    {
                        "label": "crack",
                        "bounding_box": [0.1, 0.1, 0.2, 0.2],
                        "status": "auto_unverified",
                        "model_name": "yolov8n",
                        "confidence": 0.8,
                    }
                ]
            },
        ).status_code
        == 200
    )
    assert (
        client.put(f"/api/jobs/demo_bbox/samples/{s0}/complete", json={"completed": True}).status_code
        == 400
    )

    # Accept it -> completion succeeds
    assert (
        client.put(
            f"/api/jobs/demo_bbox/samples/{s0}/annotations",
            json={
                "items": [
                    {
                        "label": "crack",
                        "bounding_box": [0.1, 0.1, 0.2, 0.2],
                        "status": "auto_accepted",
                        "model_name": "yolov8n",
                        "confidence": 0.8,
                    }
                ]
            },
        ).status_code
        == 200
    )
    assert (
        client.put(f"/api/jobs/demo_bbox/samples/{s0}/complete", json={"completed": True}).status_code
        == 200
    )

    # 6. Polygon workflow
    assert (
        client.put(
            f"/api/jobs/demo_segm/samples/{s0}/annotations",
            json={
                "items": [
                    {
                        "label": "spalling",
                        "points": [[[0.2, 0.2], [0.4, 0.2], [0.4, 0.4]]],
                        "status": "human",
                    }
                ]
            },
        ).status_code
        == 200
    )
    segm_work = client.get(f"/api/jobs/demo_segm/samples/{s0}").json()
    assert len(segm_work["items"]) == 1
    assert segm_work["items"][0]["label"] == "spalling"

    # 7. Switch to `simon` -> not assigned to demo_screening (403)
    client.post("/api/auth/logout")
    client.post("/api/auth/login", json={"username": "simon", "password": "simonpass"})
    assert client.get("/api/jobs/demo_screening/samples").status_code == 403


def test_admin_filters_preview_and_filtered_job_creation(tmp_path):
    import uuid
    from PIL import Image
    import fiftyone as fo
    from multi_annotator_toolkit import get_or_create_dataset, set_sample_screening

    ds_name = f"mat_admin_flt_{uuid.uuid4().hex[:8]}"
    root = tmp_path / "corpus"
    paths = [
        root / "bridge_a" / "pier_1" / "a1.png",
        root / "bridge_a" / "pier_2" / "a2.png",
        root / "bridge_b" / "b1.png",
    ]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), color=(80, 80, 80)).save(p)

    try:
        ds = get_or_create_dataset(ds_name, persistent=False)
        samples = [
            fo.Sample(filepath=str(paths[0]), tags=["priority"]),
            fo.Sample(filepath=str(paths[1]), tags=["priority"]),
            fo.Sample(filepath=str(paths[2]), tags=["batch_2"]),
        ]
        ds.add_samples(samples)
        ids = ds.values("id")
        set_sample_screening(ds, ids[0], "alvin", {"usable": True, "quality": "good", "gsd": 1.2})
        set_sample_screening(ds, ids[0], "simon", {"usable": True, "quality": "good", "gsd": 1.3})
        set_sample_screening(ds, ids[0], "theodore", {"usable": False, "quality": "poor", "gsd": 1.5})
        # ids[1] has 1/3 usable (minority matches usable=True, majority does not)
        set_sample_screening(ds, ids[1], "alvin", {"usable": True, "quality": "acceptable", "gsd": 3.5})
        set_sample_screening(ds, ids[1], "simon", {"usable": False, "quality": "poor", "gsd": 3.6})
        set_sample_screening(ds, ids[1], "theodore", {"usable": False, "quality": "poor", "gsd": 3.4})
        # ids[2] is unscreened (0 screeners)

        store = UserStore(tmp_path / "users.db")
        store.create_user("admin", "secret", role="admin")
        store.create_user("alvin", "alvinpass", role="annotator")
        client = TestClient(create_app(ds, store))
        assert client.post("/api/auth/login", json={"username": "admin", "password": "secret"}).status_code == 200

        # 1. Filters endpoint exposes folder hierarchy, tags, and screening schema
        flt = client.get("/api/admin/filters").json()
        assert flt["total_samples"] == 3
        folder_map = {f["path"]: f["count"] for f in flt["folders"]}
        assert folder_map["bridge_a"] == 2
        assert folder_map["bridge_a/pier_1"] == 1
        assert folder_map["bridge_b"] == 1
        tag_map = {t["tag"]: t["count"] for t in flt["tags"]}
        assert tag_map["priority"] == 2
        assert len(flt["tree_samples"]) == 3

        # 1b. Explicit sample_ids selection from the folder tree works cleanly
        prev_ids = client.post(
            "/api/admin/samples/preview",
            json={"sample_ids": [ids[0], ids[2]]},
        ).json()
        assert prev_ids["matched_count"] == 2
        assert client.post("/api/admin/samples/preview", json={"sample_ids": []}).json()["matched_count"] == 0

        # 2. Preview combines folder + multi-tag (all/any) + screening criteria + consensus modes
        prev = client.post(
            "/api/admin/samples/preview",
            json={
                "folder_prefix": "bridge_a",
                "filter_tags": ["priority"],
                "screening_consensus": "majority",
                "screening_filters": {"usable": True, "gsd": {"max": 2.0}},
            },
        ).json()
        assert prev["matched_count"] == 1
        assert prev["samples"][0]["filename"] == "a1.png"

        # 2a. Multi-tag mode: 'all' (AND) vs 'any' (OR)
        assert client.post(
            "/api/admin/samples/preview",
            json={"filter_tags": ["priority", "batch_2"], "filter_tags_mode": "all"},
        ).json()["matched_count"] == 0
        assert client.post(
            "/api/admin/samples/preview",
            json={"filter_tags": ["priority", "batch_2"], "filter_tags_mode": "any"},
        ).json()["matched_count"] == 3

        # 2b. Consensus thresholds: minority (>=1/3) matches both a1 (2/3) & a2 (1/3);
        #     majority (>=0.5) matches only a1 (2/3); full (1.0) matches neither (0).
        assert client.post(
            "/api/admin/samples/preview",
            json={"screening_consensus": "minority", "screening_filters": {"usable": True}},
        ).json()["matched_count"] == 2
        assert client.post(
            "/api/admin/samples/preview",
            json={"screening_consensus": "majority", "screening_filters": {"usable": True}},
        ).json()["matched_count"] == 1
        assert client.post(
            "/api/admin/samples/preview",
            json={"screening_consensus": "full", "screening_filters": {"usable": True}},
        ).json()["matched_count"] == 0

        # 2c. Coverage count filter: max_screeners=0 isolates unscreened b1.png
        unscreened = client.post(
            "/api/admin/samples/preview",
            json={"max_screeners": 0},
        ).json()
        assert unscreened["matched_count"] == 1
        assert unscreened["samples"][0]["filename"] == "b1.png"

        # 3. Create job with the exact same filters -> only 1 sample assigned
        res = client.post(
            "/api/admin/jobs",
            json={
                "name": "Filtered Bridge A",
                "task_type": "bbox",
                "entity_ids": ["alvin"],
                "folder_prefix": "bridge_a",
                "filter_tags": ["priority"],
                "screening_filters": {"usable": True, "gsd": {"max": 2.0}},
            },
        )
        assert res.status_code == 200
        job_id = res.json()["job"]["job_id"]
        jobs = client.get("/api/admin/jobs").json()["jobs"]
        created = next(j for j in jobs if j["job_id"] == job_id)
        assert created["total_samples"] == 1

        # 4. Edit existing job: add a 2nd user & 2nd image, then verify annotated image is locked
        store.create_user("simon", "simonpass", role="annotator")
        details = client.get(f"/api/admin/jobs/{job_id}").json()
        assert details["sample_ids"] == [ids[0]]
        assert details["locked_sample_ids"] == []

        # Add simon and ids[2] (b1.png)
        upd = client.patch(
            f"/api/admin/jobs/{job_id}",
            json={
                "name": "Filtered Bridge A + B",
                "entity_ids": ["alvin", "simon"],
                "sample_ids": [ids[0], ids[2]],
            },
        )
        assert upd.status_code == 200
        assert upd.json()["job"]["name"] == "Filtered Bridge A + B"
        assert set(upd.json()["job"]["entity_ids"]) == {"alvin", "simon"}

        # Annotate ids[0] as alvin -> ids[0] and alvin become locked
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "alvin", "password": "alvinpass"})
        assert (
            client.put(
                f"/api/jobs/{job_id}/samples/{ids[0]}/annotations",
                json={"items": [{"label": "crack", "bounding_box": [0.1, 0.1, 0.2, 0.2], "status": "human"}]},
            ).status_code
            == 200
        )
        assert client.put(f"/api/jobs/{job_id}/samples/{ids[0]}/complete", json={"completed": True}).status_code == 200

        # Switch back to admin: removing annotated ids[0] or completed user alvin is blocked (400),
        # while removing unannotated ids[2] or uncompleted user simon succeeds (200)
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "admin", "password": "secret"})
        details2 = client.get(f"/api/admin/jobs/{job_id}").json()
        assert details2["locked_sample_ids"] == [ids[0]]
        assert details2["locked_entity_ids"] == ["alvin"]

        # 4b. Per-job JSON export: Export Done (1 completed image) vs Export All (2 job images)
        exp_done = client.get(f"/api/admin/jobs/{job_id}/export?completed_only=true")
        assert exp_done.status_code == 200
        assert f"{job_id}_done.json" in exp_done.headers["content-disposition"]
        done_payload = exp_done.json()
        assert len(done_payload["images"]) == 1
        assert len(done_payload["annotations"]) == 1
        assert done_payload["images"][0]["screening"] == {}
        assert done_payload["mat-project"]["export_scope"] == {"job_id": job_id, "completed_only": True}

        exp_all = client.get(f"/api/admin/jobs/{job_id}/export?completed_only=false")
        assert exp_all.status_code == 200
        assert f"{job_id}_all.json" in exp_all.headers["content-disposition"]
        all_payload = exp_all.json()
        assert len(all_payload["images"]) == 2
        assert len(all_payload["annotations"]) == 1
        assert client.get("/api/admin/jobs/nonexistent/export").status_code == 404

        assert (
            client.patch(
                f"/api/admin/jobs/{job_id}",
                json={"entity_ids": ["alvin", "simon"], "sample_ids": [ids[2]]},
            ).status_code
            == 400
        )
        assert (
            client.patch(
                f"/api/admin/jobs/{job_id}",
                json={"entity_ids": ["simon"], "sample_ids": [ids[0], ids[2]]},
            ).status_code
            == 400
        )
        ok_trim = client.patch(
            f"/api/admin/jobs/{job_id}",
            json={"entity_ids": ["alvin"], "sample_ids": [ids[0]]},
        )
        assert ok_trim.status_code == 200

        # 5. Super-Annotator Review workflow: assign admin as reviewer, reject with image+instance issues,
        #    verify annotator sample flips back to incomplete & receives feedback, then approve.
        assert (
            client.patch(
                f"/api/admin/jobs/{job_id}",
                json={"entity_ids": ["alvin"], "reviewer_ids": ["admin"], "sample_ids": [ids[0]]},
            ).status_code
            == 200
        )
        rev_jobs = client.get("/api/reviews/jobs").json()["jobs"]
        assert any(j["job_id"] == job_id for j in rev_jobs)
        rev_items = client.get(f"/api/reviews/jobs/{job_id}/items").json()["items"]
        assert len(rev_items) == 1 and rev_items[0]["entity_id"] == "alvin"

        detail = client.get(f"/api/reviews/jobs/{job_id}/items/{ids[0]}/alvin").json()
        inst_id = detail["items"][0]["id"]
        rej = client.put(
            f"/api/reviews/jobs/{job_id}/items/{ids[0]}/alvin",
            json={
                "status": "rejected",
                "image_tags": ["Missed instance"],
                "comment": "Check top-left crack",
                "instance_issues": {inst_id: {"tags": ["Too small"], "comment": "Expand box"}},
            },
        )
        assert rej.status_code == 200

        # Annotator sees completed=False and full review feedback
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "alvin", "password": "alvinpass"})
        work = client.get(f"/api/jobs/{job_id}/samples/{ids[0]}").json()
        assert work["completed"] is False
        assert work["review"]["status"] == "rejected"
        assert work["review"]["image_tags"] == ["Missed instance"]
        assert work["review"]["instance_issues"][inst_id]["tags"] == ["Too small"]

        # Self-review & full-coverage guards:
        # 1) Sole annotator cannot be assigned as reviewer at job edit/create time (400)
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "admin", "password": "secret"})
        assert (
            client.patch(
                f"/api/admin/jobs/{job_id}",
                json={"entity_ids": ["alvin"], "reviewer_ids": ["alvin"], "sample_ids": [ids[0]]},
            ).status_code
            == 400
        )
        # 1b) Full coverage: annotator who is also the ONLY reviewer has nobody to review them (400)
        uncovered_res = client.patch(
            f"/api/admin/jobs/{job_id}",
            json={"entity_ids": ["alvin", "simon"], "reviewer_ids": ["simon"], "sample_ids": [ids[0]]},
        )
        assert uncovered_res.status_code == 400
        assert "simon" in uncovered_res.json()["detail"]
        # 2) Peer-review setup (alvin + simon both covered by admin + alvin): alvin cannot see/approve own work
        assert (
            client.patch(
                f"/api/admin/jobs/{job_id}",
                json={"entity_ids": ["alvin", "simon"], "reviewer_ids": ["admin", "alvin"], "sample_ids": [ids[0]]},
            ).status_code
            == 200
        )
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "alvin", "password": "alvinpass"})
        assert client.get(f"/api/reviews/jobs/{job_id}/items").json()["items"] == []
        assert client.get(f"/api/reviews/jobs/{job_id}/items/{ids[0]}/alvin").status_code == 403
        assert (
            client.put(
                f"/api/reviews/jobs/{job_id}/items/{ids[0]}/alvin",
                json={"status": "approved"},
            ).status_code
            == 400
        )

        # 6. Duplicate assignment check + Sessions + Option B job deletion
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "admin", "password": "secret"})

        # Creating a second bbox job with overlapping (sample, entity_id, session=None) fails (400)
        dup_res = client.post(
            "/api/admin/jobs",
            json={
                "name": "Duplicate BBox",
                "task_type": "bbox",
                "entity_ids": ["alvin"],
                "sample_ids": [ids[0]],
            },
        )
        assert dup_res.status_code == 400

        # Register a session and assign the same (sample, entity_id) under that session -> succeeds (200)
        sess_res = client.post(
            "/api/admin/sessions",
            json={"session_id": "round_2", "name": "Round 2", "description": "Post-training check"},
        )
        assert sess_res.status_code == 200
        assert any(s["session_id"] == "round_2" for s in client.get("/api/admin/sessions").json()["sessions"])

        s2_job = client.post(
            "/api/admin/jobs",
            json={
                "name": "Round 2 BBox",
                "task_type": "bbox",
                "entity_ids": ["alvin"],
                "session_id": "round_2",
                "sample_ids": [ids[0]],
            },
        )
        assert s2_job.status_code == 200
        s2_job_id = s2_job.json()["job"]["job_id"]
        # Deleting a session referenced by a job is blocked (400)
        assert client.delete("/api/admin/sessions/round_2").status_code == 400

        # Option B: Deleting the original bbox job wipes its job-specific bbox_alvin on ids[0]
        # while leaving screening and other sessions untouched
        del_res = client.delete(f"/api/admin/jobs/{job_id}")
        assert del_res.status_code == 200
        assert all(j["job_id"] != job_id for j in client.get("/api/admin/jobs").json()["jobs"])
        assert ds[ids[0]]["bbox_alvin"] is None
        assert ds[ids[0]]["screening"]["alvin"]["usable"] is True

        # Deleting s2_job unblocks deleting session round_2
        assert client.delete(f"/api/admin/jobs/{s2_job_id}").status_code == 200
        assert client.delete("/api/admin/sessions/round_2").status_code == 200

        # 7. Native FiftyOne model field -> register_existing_field -> Admin autolabel_models -> Operator pull
        from multi_annotator_toolkit import register_existing_field

        s0 = ds[ids[0]]
        s0["yolov8n_raw"] = fo.Detections(
            detections=[fo.Detection(label="crack", bounding_box=[0.2, 0.2, 0.3, 0.3], confidence=0.88)]
        )
        s0.save()
        reg = register_existing_field(ds, "yolov8n_raw", entity_type="model")
        assert reg["task"] == "bbox"
        assert reg["entity_id"] == "yolov8n_raw"
        assert reg["labels_stamped"] == 1
        assert ds[ids[0]]["yolov8n_raw"].detections[0]["status"] == "auto_unverified"

        flt2 = client.get("/api/admin/filters").json()
        assert "yolov8n_raw" in flt2["model_entities"]["bbox"]

        al_job = client.post(
            "/api/admin/jobs",
            json={
                "name": "AutoLabel BBox",
                "task_type": "bbox",
                "entity_ids": ["alvin"],
                "autolabel_models": ["yolov8n_raw"],
                "sample_ids": [ids[0]],
            },
        )
        assert al_job.status_code == 200
        al_job_id = al_job.json()["job"]["job_id"]

        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"username": "alvin", "password": "alvinpass"})
        pulled = client.post(
            f"/api/jobs/{al_job_id}/samples/{ids[0]}/autolabel",
            json={"model_entity_id": "yolov8n_raw"},
        )
        assert pulled.status_code == 200
        assert pulled.json()["count"] == 1
        assert pulled.json()["items"][0]["status"] == "auto_unverified"
        assert pulled.json()["items"][0]["model_name"] == "yolov8n_raw"
        # Non-enabled model is blocked (403)
        assert (
            client.post(
                f"/api/jobs/{al_job_id}/samples/{ids[0]}/autolabel",
                json={"model_entity_id": "other_model"},
            ).status_code
            == 403
        )
    finally:
        if fo.dataset_exists(ds_name):
            fo.delete_dataset(ds_name)
