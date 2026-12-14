"""FastAPI server for the online Multi-Annotator Toolkit Annotator UI."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import fiftyone as fo
from PIL import Image
from pydantic import BaseModel
import uvicorn

from multi_annotator_toolkit.annotations import (
    get_sample_detections,
    get_sample_polylines,
    mark_entity_completed,
    set_sample_detections,
    set_sample_polylines,
)
from multi_annotator_toolkit.annotator.auth import (
    SESSION_COOKIE_NAME,
    UserStore,
    sign_session_token,
    verify_session_token,
)
from multi_annotator_toolkit.jobs import (
    JOBS_INFO_KEY,
    create_job,
    create_session,
    delete_job,
    delete_session,
    get_job_details,
    get_review_reasons,
    get_sample_review,
    get_screening_schema,
    is_sample_completed_for_job,
    list_jobs,
    list_review_jobs,
    list_sessions,
    mark_screening_completed,
    save_sample_review,
    update_job,
    validate_screening_values,
)
from multi_annotator_toolkit.backup import build_job_export_payload
from multi_annotator_toolkit.project import CLASS_COLORS_INFO_KEY
from multi_annotator_toolkit.schema import (
    ENTITY_LIST_FIELD,
    SCREENING_FIELD,
    entity_field_name,
    ensure_dataset_schema,
    get_entity_fields,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
VALID_CONSENSUS_MODES = ("majority", "minority", "full")


class LoginPayload(BaseModel):
    username: str
    password: str


class CreateUserPayload(BaseModel):
    username: str
    password: str
    role: str = "annotator"


class UpdateUserPayload(BaseModel):
    active: bool | None = None
    role: str | None = None
    password: str | None = None


class SampleFilterPayload(BaseModel):
    filter_tags: list[str] | None = None
    filter_tags_mode: str = "all"
    folder_prefix: str | None = None
    screening_filters: dict[str, Any] | None = None
    screening_consensus: str = "majority"
    min_screeners: int | None = None
    max_screeners: int | None = None
    min_annotators: int | None = None
    max_annotators: int | None = None
    sample_ids: list[str] | None = None
    limit: int = 24


class CreateJobPayload(BaseModel):
    name: str
    task_type: str
    entity_ids: list[str]
    reviewer_ids: list[str] | None = None
    autolabel_models: list[str] | None = None
    session_id: str | None = None
    classes: list[str] | None = None
    filter_tags: list[str] | None = None
    filter_tags_mode: str = "all"
    folder_prefix: str | None = None
    screening_filters: dict[str, Any] | None = None
    screening_consensus: str = "majority"
    min_screeners: int | None = None
    max_screeners: int | None = None
    min_annotators: int | None = None
    max_annotators: int | None = None
    sample_ids: list[str] | None = None


class UpdateJobPayload(BaseModel):
    name: str | None = None
    entity_ids: list[str] | None = None
    reviewer_ids: list[str] | None = None
    autolabel_models: list[str] | None = None
    filter_tags: list[str] | None = None
    filter_tags_mode: str = "all"
    folder_prefix: str | None = None
    screening_filters: dict[str, Any] | None = None
    screening_consensus: str = "majority"
    min_screeners: int | None = None
    max_screeners: int | None = None
    min_annotators: int | None = None
    max_annotators: int | None = None
    sample_ids: list[str] | None = None


class LoadAutoLabelsPayload(BaseModel):
    model_entity_id: str


class CreateSessionPayload(BaseModel):
    session_id: str
    name: str = ""
    description: str = ""


class ReviewSavePayload(BaseModel):
    status: str
    image_tags: list[str] | None = None
    comment: str = ""
    instance_issues: dict[str, dict[str, Any]] | None = None


class AnnotationsPayload(BaseModel):
    items: list[dict[str, Any]]


class ScreeningSavePayload(BaseModel):
    values: dict[str, Any]
    completed: bool = True


class CompletePayload(BaseModel):
    completed: bool = True


def create_app(
    dataset: fo.Dataset,
    user_store: UserStore,
    *,
    secure_cookie: bool = False,
) -> FastAPI:
    """Create the FastAPI Annotator UI application bound to `dataset` and `user_store`."""
    ensure_dataset_schema(dataset)
    cookie_secret = user_store.get_cookie_secret()

    app = FastAPI(title="Multi-Annotator Toolkit — Annotator UI", version="0.6.2")

    def get_current_user(request: Request) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE_NAME, "")
        parsed = verify_session_token(token, cookie_secret)
        if not parsed:
            raise HTTPException(status_code=401, detail="Not authenticated.")
        user = user_store.get_user(parsed["username"])
        if user is None or not user["active"]:
            raise HTTPException(status_code=401, detail="Account disabled or missing.")
        return user

    def require_admin(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user["role"] != "admin":
            raise HTTPException(status_code=403, detail="Admin role required.")
        return user

    def _get_job_for_user(job_id: str, user: dict[str, Any]) -> dict[str, Any]:
        jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        if user["role"] != "admin" and user["username"] not in job["entity_ids"]:
            raise HTTPException(status_code=403, detail="You are not assigned to this job.")
        return dict(job)

    def _verify_sample_in_job(sample_id: str, job: dict[str, Any]) -> fo.Sample:
        try:
            sample = dataset[sample_id]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Sample {sample_id!r} not found.") from exc
        if job["job_tag"] not in sample.tags:
            raise HTTPException(status_code=404, detail="Sample does not belong to this job.")
        return sample

    auth_logger = logging.getLogger("uvicorn.error")

    def _client_ip(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    # --- Auth Endpoints ---
    @app.post("/api/auth/login")
    def api_login(payload: LoginPayload, request: Request, response: Response):
        ip = _client_ip(request)
        user = user_store.authenticate(payload.username, payload.password)
        if user is None:
            auth_logger.warning("AUTH FAIL user=%s ip=%s", payload.username, ip)
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        auth_logger.info("AUTH OK user=%s role=%s ip=%s", user["username"], user["role"], ip)
        token = sign_session_token(user["username"], user["role"], cookie_secret)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=secure_cookie,
        )
        return {"user": user}

    @app.post("/api/auth/logout")
    def api_logout(response: Response):
        response.delete_cookie(SESSION_COOKIE_NAME)
        return {"ok": True}

    @app.get("/api/auth/me")
    def api_me(user: dict[str, Any] = Depends(get_current_user)):
        return {
            "user": user,
            "dataset": dataset.name,
            "default_classes": list(dataset.default_classes or []),
        }

    # --- Admin Endpoints ---
    @app.get("/api/admin/users")
    def api_admin_list_users(_: dict[str, Any] = Depends(require_admin)):
        return {"users": user_store.list_users()}

    @app.post("/api/admin/users")
    def api_admin_create_user(
        payload: CreateUserPayload, _: dict[str, Any] = Depends(require_admin)
    ):
        try:
            user = user_store.create_user(payload.username, payload.password, role=payload.role)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"user": user}

    @app.patch("/api/admin/users/{username}")
    def api_admin_update_user(
        username: str,
        payload: UpdateUserPayload,
        _: dict[str, Any] = Depends(require_admin),
    ):
        try:
            user = user_store.update_user(
                username,
                active=payload.active,
                role=payload.role,
                password=payload.password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"user": user}

    def _dataset_folder_root(fps: list[str] | None = None) -> str | None:
        if fps is None:
            fps = dataset.values("filepath")
        if not fps:
            return None
        parents = [os.path.dirname(fp) for fp in fps]
        return os.path.commonpath(parents)

    def _sample_rel_folder(filepath: str, root: str | None) -> str:
        if root is None:
            return "."
        parent = os.path.dirname(filepath)
        if parent == root:
            return "."
        rel = os.path.relpath(parent, root).replace("\\", "/")
        return rel or "."

    def _value_matches_condition(val: Any, cond: Any, ftype: str | None) -> bool:
        if ftype == "bool":
            return val is bool(cond)
        if ftype == "choice":
            return val == cond
        if ftype == "multi_choice":
            required = cond if isinstance(cond, list) else [cond]
            cur = val if isinstance(val, list) else []
            return all(r in cur for r in required)
        if ftype == "number":
            if not isinstance(cond, dict) or val is None:
                return False
            fval = float(val)
            min_v = cond.get("min")
            max_v = cond.get("max")
            if min_v is not None and fval < float(min_v):
                return False
            if max_v is not None and fval > float(max_v):
                return False
            return True
        return val == cond

    def _matches_screening_filters(
        sample_screening: dict[str, Any],
        screening_filters: dict[str, Any] | None,
        schema_by_key: dict[str, dict[str, Any]],
        consensus_mode: str = "majority",
    ) -> bool:
        if consensus_mode not in VALID_CONSENSUS_MODES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid screening_consensus {consensus_mode!r}; expected one of {VALID_CONSENSUS_MODES}.",
            )
        if not screening_filters:
            return True

        entity_dicts = [v for v in sample_screening.values() if isinstance(v, dict)]
        for key, cond in screening_filters.items():
            if cond is None or cond == "":
                continue
            spec = schema_by_key.get(key)
            ftype = spec["type"] if spec else None
            if ftype == "number" and isinstance(cond, dict):
                if cond.get("min") is None and cond.get("max") is None:
                    continue

            answers = [d.get(key) for d in entity_dicts if d.get(key) is not None]
            if not answers:
                return False
            hits = sum(1 for v in answers if _value_matches_condition(v, cond, ftype))
            ratio = hits / len(answers)
            if consensus_mode == "full":
                if hits != len(answers):
                    return False
            elif consensus_mode == "minority":
                if ratio < (1.0 / 3.0) - 1e-9:
                    return False
            else:  # "majority"
                if ratio < 0.5 - 1e-9:
                    return False
        return True

    def _filter_samples(
        *,
        filter_tags: list[str] | None = None,
        filter_tags_mode: str = "all",
        folder_prefix: str | None = None,
        screening_filters: dict[str, Any] | None = None,
        screening_consensus: str = "majority",
        min_screeners: int | None = None,
        max_screeners: int | None = None,
        min_annotators: int | None = None,
        max_annotators: int | None = None,
        sample_ids: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        if filter_tags_mode not in ("all", "any"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid filter_tags_mode {filter_tags_mode!r}; expected 'all' or 'any'.",
            )
        if sample_ids is not None and len(sample_ids) == 0:
            return [], int(dataset.count("id"))
        schema_by_key = {f["key"]: f for f in get_screening_schema(dataset)}
        clean_folder = (folder_prefix or "").strip().strip("/")
        clean_tags = [str(t).strip() for t in (filter_tags or []) if str(t).strip()]
        id_set = set(sample_ids) if sample_ids is not None else None

        ids, fps, tags_list, scr_list, ent_list = dataset.values(
            ["id", "filepath", "tags", SCREENING_FIELD, ENTITY_LIST_FIELD]
        )
        root = _dataset_folder_root(fps)

        matched: list[dict[str, Any]] = []
        for sid, fp, stags, raw_scr, raw_ents in zip(ids, fps, tags_list, scr_list, ent_list):
            if id_set is not None and sid not in id_set:
                continue
            if clean_tags:
                tag_set = set(stags or [])
                if filter_tags_mode == "all":
                    if not all(t in tag_set for t in clean_tags):
                        continue
                else:
                    if not any(t in tag_set for t in clean_tags):
                        continue
            rel = _sample_rel_folder(fp, root)
            if clean_folder and clean_folder != ".":
                if rel != clean_folder and not rel.startswith(f"{clean_folder}/"):
                    continue
            elif clean_folder == ".":
                if rel != ".":
                    continue

            sample_screening = (
                {k: v for k, v in raw_scr.items() if isinstance(v, dict)}
                if isinstance(raw_scr, dict)
                else {}
            )
            n_screeners = len(sample_screening)
            if min_screeners is not None and n_screeners < min_screeners:
                continue
            if max_screeners is not None and n_screeners > max_screeners:
                continue

            n_annotators = len(set(raw_ents or []))
            if min_annotators is not None and n_annotators < min_annotators:
                continue
            if max_annotators is not None and n_annotators > max_annotators:
                continue

            if not _matches_screening_filters(
                sample_screening, screening_filters, schema_by_key, screening_consensus
            ):
                continue
            matched.append(
                {
                    "id": sid,
                    "filename": os.path.basename(fp),
                    "folder": rel,
                    "tags": [t for t in (stags or []) if not t.startswith("job:")],
                    "screener_count": n_screeners,
                    "annotator_count": n_annotators,
                }
            )
        return matched, len(ids)

    @app.get("/api/admin/sessions")
    def api_admin_list_sessions(_: dict[str, Any] = Depends(require_admin)):
        return {"sessions": list_sessions(dataset)}

    @app.post("/api/admin/sessions")
    def api_admin_create_session(
        payload: CreateSessionPayload, _: dict[str, Any] = Depends(require_admin)
    ):
        try:
            sess = create_session(
                dataset,
                payload.session_id,
                name=payload.name,
                description=payload.description,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"session": sess}

    @app.delete("/api/admin/sessions/{session_id}")
    def api_admin_delete_session(
        session_id: str, _: dict[str, Any] = Depends(require_admin)
    ):
        try:
            return delete_session(dataset, session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/admin/jobs")
    def api_admin_list_jobs(_: dict[str, Any] = Depends(require_admin)):
        return {"jobs": list_jobs(dataset)}

    @app.get("/api/admin/filters")
    def api_admin_filters(_: dict[str, Any] = Depends(require_admin)):
        """Return available FiftyOne tags, folder hierarchy, and screening schema for job filtering."""
        counts = dataset.count_sample_tags()
        tags = [
            {"tag": tag, "count": int(cnt)}
            for tag, cnt in sorted(counts.items())
            if not tag.startswith("job:")
        ]
        ids, fps = dataset.values(["id", "filepath"])
        root = _dataset_folder_root(fps)
        folder_counts: dict[str, int] = {}
        tree_samples: list[dict[str, str]] = []
        for sid, fp in zip(ids, fps):
            rel = _sample_rel_folder(fp, root)
            tree_samples.append(
                {
                    "id": sid,
                    "filename": os.path.basename(fp),
                    "folder": rel,
                }
            )
            if rel == ".":
                folder_counts["."] = folder_counts.get(".", 0) + 1
            else:
                parts = rel.split("/")
                for i in range(1, len(parts) + 1):
                    prefix = "/".join(parts[:i])
                    folder_counts[prefix] = folder_counts.get(prefix, 0) + 1
        tree_samples.sort(key=lambda x: (x["folder"] != ".", x["folder"], x["filename"]))
        folders = [
            {"path": p, "count": c}
            for p, c in sorted(folder_counts.items(), key=lambda kv: (kv[0] != ".", kv[0]))
        ]
        model_entities: dict[str, list[str]] = {"bbox": [], "segm": []}
        for meta in get_entity_fields(dataset).values():
            if meta.get("entity_type") == "model" and meta.get("task") in model_entities:
                eid = meta["entity_id"]
                if eid not in model_entities[meta["task"]]:
                    model_entities[meta["task"]].append(eid)
        for k in model_entities:
            model_entities[k].sort()

        return {
            "total_samples": len(ids),
            "tags": tags,
            "folders": folders,
            "tree_samples": tree_samples,
            "screening_schema": get_screening_schema(dataset),
            "model_entities": model_entities,
        }

    @app.post("/api/admin/samples/preview")
    def api_admin_preview_samples(
        payload: SampleFilterPayload, _: dict[str, Any] = Depends(require_admin)
    ):
        """Preview matched sample count and thumbnails for Admin job creation filters."""
        matched, total_samples = _filter_samples(
            filter_tags=payload.filter_tags,
            filter_tags_mode=payload.filter_tags_mode,
            folder_prefix=payload.folder_prefix,
            screening_filters=payload.screening_filters,
            screening_consensus=payload.screening_consensus,
            min_screeners=payload.min_screeners,
            max_screeners=payload.max_screeners,
            min_annotators=payload.min_annotators,
            max_annotators=payload.max_annotators,
            sample_ids=payload.sample_ids,
        )
        limit = max(1, min(100, int(payload.limit or 24)))
        return {
            "total_samples": total_samples,
            "matched_count": len(matched),
            "matched_ids": [m["id"] for m in matched],
            "samples": matched[:limit],
        }

    @app.post("/api/admin/jobs")
    def api_admin_create_job(
        payload: CreateJobPayload, _: dict[str, Any] = Depends(require_admin)
    ):
        matched, _ = _filter_samples(
            filter_tags=payload.filter_tags,
            filter_tags_mode=payload.filter_tags_mode,
            folder_prefix=payload.folder_prefix,
            screening_filters=payload.screening_filters,
            screening_consensus=payload.screening_consensus,
            min_screeners=payload.min_screeners,
            max_screeners=payload.max_screeners,
            min_annotators=payload.min_annotators,
            max_annotators=payload.max_annotators,
            sample_ids=payload.sample_ids,
        )
        view = dataset.select([m["id"] for m in matched])
        try:
            job = create_job(
                view,
                name=payload.name,
                task_type=payload.task_type,  # type: ignore[arg-type]
                entity_ids=payload.entity_ids,
                reviewer_ids=payload.reviewer_ids,
                autolabel_models=payload.autolabel_models,
                session_id=payload.session_id,
                classes=payload.classes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job}

    @app.get("/api/admin/jobs/{job_id}/export")
    def api_admin_export_job(
        job_id: str,
        completed_only: bool = False,
        _: dict[str, Any] = Depends(require_admin),
    ):
        try:
            payload = build_job_export_payload(
                dataset, job_id, completed_only=completed_only
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        suffix = "done" if completed_only else "all"
        filename = f"{job_id}_{suffix}.json"
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/admin/jobs/{job_id}")
    def api_admin_get_job(job_id: str, _: dict[str, Any] = Depends(require_admin)):
        try:
            return get_job_details(dataset, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/admin/jobs/{job_id}")
    def api_admin_update_job(
        job_id: str,
        payload: UpdateJobPayload,
        _: dict[str, Any] = Depends(require_admin),
    ):
        matched, _ = _filter_samples(
            filter_tags=payload.filter_tags,
            filter_tags_mode=payload.filter_tags_mode,
            folder_prefix=payload.folder_prefix,
            screening_filters=payload.screening_filters,
            screening_consensus=payload.screening_consensus,
            min_screeners=payload.min_screeners,
            max_screeners=payload.max_screeners,
            min_annotators=payload.min_annotators,
            max_annotators=payload.max_annotators,
            sample_ids=payload.sample_ids,
        )
        try:
            job = update_job(
                dataset,
                job_id,
                name=payload.name,
                entity_ids=payload.entity_ids,
                reviewer_ids=payload.reviewer_ids,
                autolabel_models=payload.autolabel_models,
                sample_ids=[m["id"] for m in matched],
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job": job}

    @app.delete("/api/admin/jobs/{job_id}")
    def api_admin_delete_job(job_id: str, _: dict[str, Any] = Depends(require_admin)):
        try:
            return delete_job(dataset, job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/admin/schema")
    def api_get_project_schema(_: dict[str, Any] = Depends(require_admin)):
        """Read-only view of the active project schema (managed via project.yaml + mat-config)."""
        return {
            "dataset": dataset.name,
            "classes": list(dataset.default_classes or []),
            "class_colors": dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {}),
            "screening_schema": get_screening_schema(dataset),
            "review_reasons": get_review_reasons(dataset),
        }

    @app.get("/api/admin/tags")
    def api_admin_tags(_: dict[str, Any] = Depends(require_admin)):
        """Return native FiftyOne sample tags (excluding internal job:* tags) with sample counts."""
        counts = dataset.count_sample_tags()
        tags = [
            {"tag": tag, "count": int(cnt)}
            for tag, cnt in sorted(counts.items())
            if not tag.startswith("job:")
        ]
        return {"total_samples": len(dataset), "tags": tags}

    # --- Operator Job & Sample Endpoints ---
    @app.get("/api/jobs")
    def api_my_jobs(user: dict[str, Any] = Depends(get_current_user)):
        eid = user["username"]
        jobs = list_jobs(dataset, entity_id=eid)
        return {"jobs": jobs}

    @app.get("/api/jobs/{job_id}/samples")
    def api_job_samples(job_id: str, user: dict[str, Any] = Depends(get_current_user)):
        job = _get_job_for_user(job_id, user)
        eid = user["username"]
        task_type = job["task_type"]
        session_id = job.get("session_id")
        field_name = (
            entity_field_name(task_type, eid, session_id=session_id)
            if task_type in ("bbox", "segm")
            else None
        )

        view = dataset.match_tags(job["job_tag"])
        items: list[dict[str, Any]] = []
        for sample in view:
            completed = is_sample_completed_for_job(sample, job, eid)
            label_count = 0
            unverified_count = 0
            if field_name and sample.has_field(field_name) and sample[field_name] is not None:
                container = sample[field_name]
                labels = container.detections if task_type == "bbox" else container.polylines
                label_count = len(labels)
                unverified_count = sum(
                    1
                    for lbl in labels
                    if lbl.get_attribute_value("status", "human") == "auto_unverified"
                )
            all_scr = sample[SCREENING_FIELD] or {}
            my_scr = dict(all_scr.get(eid) or {}) if isinstance(all_scr, dict) else {}
            rev = get_sample_review(sample, job_id, eid)
            items.append(
                {
                    "id": sample.id,
                    "filename": Path(sample.filepath).name,
                    "completed": completed,
                    "label_count": label_count,
                    "unverified_count": unverified_count,
                    "screening": my_scr,
                    "review_status": rev["status"] if rev else None,
                }
            )
        return {
            "job": job,
            "screening_schema": job.get("screening_schema") or get_screening_schema(dataset),
            "classes": job.get("classes") or list(dataset.default_classes or []),
            "class_colors": dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {}),
            "samples": items,
        }

    @app.get("/api/samples/{sample_id}/image")
    def api_sample_image(
        sample_id: str,
        thumb: int | None = None,
        _: dict[str, Any] = Depends(get_current_user),
    ):
        try:
            sample = dataset[sample_id]
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Sample not found.") from exc
        img_path = Path(sample.filepath)
        if not img_path.is_file():
            raise HTTPException(status_code=404, detail="Image file missing on disk.")
        if thumb is not None:
            size = max(32, min(512, int(thumb)))
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=80)
            return Response(
                content=buf.getvalue(),
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=3600"},
            )
        return FileResponse(img_path)

    @app.get("/api/jobs/{job_id}/samples/{sample_id}")
    def api_get_sample_work(
        job_id: str, sample_id: str, user: dict[str, Any] = Depends(get_current_user)
    ):
        job = _get_job_for_user(job_id, user)
        sample = _verify_sample_in_job(sample_id, job)
        eid = user["username"]
        task_type = job["task_type"]
        session_id = job.get("session_id")

        items: list[dict[str, Any]] = []
        if task_type == "bbox":
            items = get_sample_detections(dataset, sample_id, eid, session_id=session_id)
        elif task_type == "segm":
            items = get_sample_polylines(dataset, sample_id, eid, session_id=session_id)

        all_scr = sample[SCREENING_FIELD] or {}
        my_scr = dict(all_scr.get(eid) or {}) if isinstance(all_scr, dict) else {}
        return {
            "sample_id": sample.id,
            "filename": Path(sample.filepath).name,
            "task_type": task_type,
            "completed": is_sample_completed_for_job(sample, job, eid),
            "items": items,
            "screening": my_scr,
            "screening_schema": job.get("screening_schema") or get_screening_schema(dataset),
            "classes": job.get("classes") or list(dataset.default_classes or []),
            "review": get_sample_review(sample, job_id, eid),
        }

    @app.put("/api/jobs/{job_id}/samples/{sample_id}/annotations")
    def api_save_annotations(
        job_id: str,
        sample_id: str,
        payload: AnnotationsPayload,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        job = _get_job_for_user(job_id, user)
        _verify_sample_in_job(sample_id, job)
        task_type = job["task_type"]
        if task_type not in ("bbox", "segm"):
            raise HTTPException(status_code=400, detail="This job is an image screening job, not geometry annotation.")
        eid = user["username"]
        session_id = job.get("session_id")
        try:
            if task_type == "bbox":
                set_sample_detections(dataset, sample_id, eid, payload.items, session_id=session_id)
            else:
                set_sample_polylines(dataset, sample_id, eid, payload.items, session_id=session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "count": len(payload.items)}

    @app.post("/api/jobs/{job_id}/samples/{sample_id}/autolabel")
    def api_load_autolabels(
        job_id: str,
        sample_id: str,
        payload: LoadAutoLabelsPayload,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        """Fetch model predictions for `sample_id` as `auto_unverified` items for the operator."""
        job = _get_job_for_user(job_id, user)
        sample = _verify_sample_in_job(sample_id, job)
        task_type = job["task_type"]
        if task_type not in ("bbox", "segm"):
            raise HTTPException(
                status_code=400, detail="Auto-labels are only supported for bbox and segm jobs."
            )
        allowed = list(job.get("autolabel_models") or [])
        if payload.model_entity_id not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Model {payload.model_entity_id!r} is not enabled for this job.",
            )

        fields = get_entity_fields(dataset, task=task_type)
        model_field = next(
            (
                fname
                for fname, meta in fields.items()
                if meta.get("entity_type") == "model"
                and meta.get("entity_id") == payload.model_entity_id
            ),
            None,
        )
        if model_field is None:
            raise HTTPException(
                status_code=404,
                detail=f"Registered model field for {payload.model_entity_id!r} ({task_type}) not found.",
            )

        container = sample[model_field] if sample.has_field(model_field) else None
        items: list[dict[str, Any]] = []
        if container is not None:
            if task_type == "bbox":
                for det in container.detections:
                    items.append(
                        {
                            "label": det.label,
                            "bounding_box": [float(v) for v in det.bounding_box],
                            "status": "auto_unverified",
                            "model_name": det.get_attribute_value("model_name", None)
                            or payload.model_entity_id,
                            "confidence": float(det.confidence)
                            if det.confidence is not None
                            else None,
                        }
                    )
            else:
                for pl in container.polylines:
                    items.append(
                        {
                            "label": pl.label,
                            "points": [[[float(x), float(y)] for x, y in ring] for ring in pl.points],
                            "status": "auto_unverified",
                            "model_name": pl.get_attribute_value("model_name", None)
                            or payload.model_entity_id,
                            "confidence": float(pl.confidence)
                            if pl.confidence is not None
                            else None,
                        }
                    )
        return {
            "model_entity_id": payload.model_entity_id,
            "count": len(items),
            "items": items,
        }

    @app.put("/api/jobs/{job_id}/samples/{sample_id}/screening")
    def api_save_screening(
        job_id: str,
        sample_id: str,
        payload: ScreeningSavePayload,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        job = _get_job_for_user(job_id, user)
        _verify_sample_in_job(sample_id, job)
        if job["task_type"] != "screening":
            raise HTTPException(status_code=400, detail="This job is not an image screening job.")
        if payload.completed:
            schema = job.get("screening_schema") or get_screening_schema(dataset)
            try:
                validate_screening_values(schema, payload.values)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        mark_screening_completed(
            dataset, sample_id, user["username"], payload.values, completed=payload.completed
        )
        return {"ok": True, "completed": payload.completed}

    @app.put("/api/jobs/{job_id}/samples/{sample_id}/complete")
    def api_set_complete(
        job_id: str,
        sample_id: str,
        payload: CompletePayload,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        job = _get_job_for_user(job_id, user)
        sample = _verify_sample_in_job(sample_id, job)
        eid = user["username"]
        if job["task_type"] == "screening":
            if payload.completed:
                schema = job.get("screening_schema") or get_screening_schema(dataset)
                all_scr = sample[SCREENING_FIELD] or {}
                existing = dict(all_scr.get(eid) or {}) if isinstance(all_scr, dict) else {}
                try:
                    validate_screening_values(schema, existing)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            mark_screening_completed(dataset, sample_id, eid, {}, completed=payload.completed)
            return {"ok": True, "completed": payload.completed}

        try:
            mark_entity_completed(
                dataset,
                sample_id,
                eid,
                completed=payload.completed,
                session_id=job.get("session_id"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "completed": payload.completed}

    # --- Super-Annotator / Reviewer Endpoints ---
    def _get_job_for_reviewer(job_id: str, user: dict[str, Any]) -> dict[str, Any]:
        jobs = dict(dataset.info.get(JOBS_INFO_KEY, {}))
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        reviewers = list(job.get("reviewer_ids") or [])
        if user["role"] != "admin" and user["username"] not in reviewers:
            raise HTTPException(status_code=403, detail="You are not assigned as a reviewer for this job.")
        return dict(job)

    @app.get("/api/reviews/jobs")
    def api_review_jobs(user: dict[str, Any] = Depends(get_current_user)):
        rid = None if user["role"] == "admin" else user["username"]
        return {
            "jobs": list_review_jobs(
                dataset, reviewer_id=rid, exclude_entity_id=user["username"]
            )
        }

    @app.get("/api/reviews/jobs/{job_id}/items")
    def api_review_job_items(job_id: str, user: dict[str, Any] = Depends(get_current_user)):
        job = _get_job_for_reviewer(job_id, user)
        view = dataset.match_tags(job["job_tag"])
        items: list[dict[str, Any]] = []
        for sample in view:
            for eid in job["entity_ids"]:
                if eid == user["username"]:
                    continue
                done = is_sample_completed_for_job(sample, job, eid)
                rev = get_sample_review(sample, job_id, eid)
                if not done and rev is None:
                    continue
                items.append(
                    {
                        "sample_id": sample.id,
                        "entity_id": eid,
                        "filename": Path(sample.filepath).name,
                        "completed": done,
                        "review_status": rev["status"] if rev else None,
                        "issue_count": len(rev.get("instance_issues") or {}) if rev else 0,
                    }
                )
        return {
            "job": job,
            "class_colors": dict(dataset.info.get(CLASS_COLORS_INFO_KEY) or {}),
            "review_reasons": get_review_reasons(dataset),
            "items": items,
        }

    @app.get("/api/reviews/jobs/{job_id}/items/{sample_id}/{entity_id}")
    def api_review_item_detail(
        job_id: str,
        sample_id: str,
        entity_id: str,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        job = _get_job_for_reviewer(job_id, user)
        if entity_id == user["username"]:
            raise HTTPException(
                status_code=403, detail="Reviewers cannot review their own annotations."
            )
        sample = _verify_sample_in_job(sample_id, job)
        task_type = job["task_type"]
        session_id = job.get("session_id")
        labels: list[dict[str, Any]] = []
        if task_type == "bbox":
            labels = get_sample_detections(dataset, sample_id, entity_id, session_id=session_id)
        elif task_type == "segm":
            labels = get_sample_polylines(dataset, sample_id, entity_id, session_id=session_id)
        all_scr = sample[SCREENING_FIELD] or {}
        ent_scr = dict(all_scr.get(entity_id) or {}) if isinstance(all_scr, dict) else {}
        return {
            "sample_id": sample.id,
            "entity_id": entity_id,
            "filename": Path(sample.filepath).name,
            "task_type": task_type,
            "completed": is_sample_completed_for_job(sample, job, entity_id),
            "items": labels,
            "screening": ent_scr,
            "screening_schema": job.get("screening_schema") or get_screening_schema(dataset),
            "review": get_sample_review(sample, job_id, entity_id),
            "review_reasons": get_review_reasons(dataset),
        }

    @app.put("/api/reviews/jobs/{job_id}/items/{sample_id}/{entity_id}")
    def api_save_review_item(
        job_id: str,
        sample_id: str,
        entity_id: str,
        payload: ReviewSavePayload,
        user: dict[str, Any] = Depends(get_current_user),
    ):
        job = _get_job_for_reviewer(job_id, user)
        _verify_sample_in_job(sample_id, job)
        try:
            rec = save_sample_review(
                dataset,
                sample_id,
                job_id,
                entity_id,
                user["username"],
                status=payload.status,
                image_tags=payload.image_tags,
                comment=payload.comment,
                instance_issues=payload.instance_issues,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "review": rec}

    # --- Static Frontend ---
    if STATIC_DIR.is_dir():
        @app.middleware("http")
        async def _no_cache_static(request: Request, call_next):
            response = await call_next(request)
            if request.url.path == "/" or request.url.path.startswith("/static/"):
                response.headers["Cache-Control"] = "no-store"
            return response

        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(STATIC_DIR / "index.html")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the online Multi-Annotator Toolkit Annotator UI."
    )
    parser.add_argument("--dataset", required=True, help="Persistent FiftyOne dataset name.")
    parser.add_argument("--users-db", default=".mat_users.db", help="Path to SQLite users DB.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000).")
    parser.add_argument(
        "--secure-cookie",
        action="store_true",
        help="Set Secure flag on session cookies (enable when serving behind HTTPS).",
    )
    args = parser.parse_args()

    if not fo.dataset_exists(args.dataset):
        raise SystemExit(f"FiftyOne dataset '{args.dataset}' does not exist.")
    dataset = fo.load_dataset(args.dataset)
    store = UserStore(args.users_db)
    if not store.list_users():
        print(
            "Warning: No users exist yet. Create an admin user with:\n"
            f"  uv run mat-admin --users-db {args.users_db} create-user --username admin --password <pw> --role admin"
        )
    app = create_app(dataset, store, secure_cookie=args.secure_cookie)
    uvicorn.run(app, host=args.host, port=args.port)
