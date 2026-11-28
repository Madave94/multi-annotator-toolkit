"""Tests for Quality Screening diagnostics/export and Native FiftyOne Auto-Labeling."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import fiftyone as fo
from PIL import Image
import pytest

from multi_annotator_toolkit import (
    analyze_screening,
    create_job,
    export_screening_tables,
    get_entity_fields,
    get_or_create_dataset,
    register_existing_field,
    set_sample_screening,
    set_screening_schema,
)
from multi_annotator_toolkit.annotator.auth import UserStore
from multi_annotator_toolkit.annotator.server import create_app


@pytest.fixture
def temp_dataset():
    name = f"mat_phase4_{uuid.uuid4().hex[:8]}"
    ds = get_or_create_dataset(name, persistent=False)
    yield ds
    if fo.dataset_exists(name):
        fo.delete_dataset(name)


def _make_img(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 100), color=(80, 110, 140)).save(path)
    return path


def test_screening_diagnostics_and_csv_export(temp_dataset, tmp_path):
    """Verify Krippendorff's α, exact agreement, disagreement detection, and CSV/JSON export."""
    set_screening_schema(
        temp_dataset,
        [
            {"key": "usable", "label": "Usable?", "type": "bool"},
            {"key": "lighting", "label": "Lighting", "type": "choice", "options": ["day", "night"]},
            {"key": "issues", "label": "Issues", "type": "multi_choice", "options": ["blur", "glare"]},
            {"key": "quality", "label": "Quality", "type": "number", "min": 1, "max": 5},
        ],
    )
    samples = [
        fo.Sample(filepath=str(_make_img(tmp_path / f"img_{i}.png")))
        for i in range(4)
    ]
    temp_dataset.add_samples(samples)
    ids = temp_dataset.values("id")

    # img_0: alvin & simon agree on everything
    set_sample_screening(temp_dataset, ids[0], "alvin", {"usable": True, "lighting": "day", "issues": ["blur"], "quality": 4})
    set_sample_screening(temp_dataset, ids[0], "simon", {"usable": True, "lighting": "day", "issues": ["blur"], "quality": 4})

    # img_1: alvin & simon agree on everything (different class so D_e > 0)
    set_sample_screening(temp_dataset, ids[1], "alvin", {"usable": False, "lighting": "night", "issues": ["glare"], "quality": 2})
    set_sample_screening(temp_dataset, ids[1], "simon", {"usable": False, "lighting": "night", "issues": ["glare"], "quality": 2})

    # img_2: disagreement on usable + lighting + quality
    set_sample_screening(temp_dataset, ids[2], "alvin", {"usable": True, "lighting": "day", "issues": ["blur"], "quality": 5})
    set_sample_screening(temp_dataset, ids[2], "simon", {"usable": False, "lighting": "night", "issues": ["blur", "glare"], "quality": 1})

    # img_3: unscreened

    report = analyze_screening(temp_dataset)
    assert report["total_images"] == 4
    assert report["screened_images"] == 3
    assert report["unscreened_images"] == 1
    assert report["disagreed_images"] == 1
    assert report["disagreed_sample_ids"] == [ids[2]]

    usable_stats = report["attributes"]["usable"]
    assert usable_stats["screened_images"] == 3
    assert usable_stats["multi_screened_images"] == 3
    assert usable_stats["exact_agreement"] == round(2 / 3, 4)
    assert usable_stats["krippendorff_alpha"] is not None
    assert -1.0 <= usable_stats["krippendorff_alpha"] <= 1.0

    # Export CSVs + JSON
    out = export_screening_tables(temp_dataset, tmp_path / "screening_out")
    long_rows = list(csv.DictReader(Path(out["long_csv"]).open(encoding="utf-8")))
    assert len(long_rows) == 6  # 3 images × 2 screeners
    cons_rows = list(csv.DictReader(Path(out["consensus_csv"]).open(encoding="utf-8")))
    assert len(cons_rows) == 4
    disagreed_rows = [r for r in cons_rows if r["has_disagreement"] == "True"]
    assert len(disagreed_rows) == 1
    assert disagreed_rows[0]["sample_id"] == ids[2]
    loaded_json = json.loads(Path(out["summary_json"]).read_text(encoding="utf-8"))
    assert loaded_json["disagreed_images"] == 1


def test_register_existing_field_and_autolabel_api(temp_dataset, tmp_path):
    """Verify native FiftyOne field registration (Detections & Polylines) and on-demand Auto-Label API."""
    temp_dataset.default_classes = ["crack", "spalling"]
    s1 = fo.Sample(
        filepath=str(_make_img(tmp_path / "a.png")),
        rtdetr_preds=fo.Detections(
            detections=[
                fo.Detection(label="crack", bounding_box=[0.1, 0.2, 0.3, 0.4], confidence=0.88),
            ]
        ),
        sam_preds=fo.Polylines(
            polylines=[
                fo.Polyline(
                    label="spalling",
                    points=[[[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]]],
                    closed=True,
                    filled=True,
                    confidence=0.91,
                )
            ]
        ),
    )
    temp_dataset.add_sample(s1)
    sid = temp_dataset.first().id

    # Register both native FiftyOne fields
    res_det = register_existing_field(temp_dataset, "rtdetr_preds", entity_id="rtdetr_v2", entity_type="model")
    assert res_det["task"] == "bbox"
    assert res_det["entity_id"] == "rtdetr_v2"
    assert res_det["labels_stamped"] == 1

    res_seg = register_existing_field(temp_dataset, "sam_preds", entity_id="sam2", entity_type="model")
    assert res_seg["task"] == "segm"
    assert res_seg["entity_id"] == "sam2"
    assert res_seg["labels_stamped"] == 1

    fields = get_entity_fields(temp_dataset)
    assert fields["rtdetr_preds"]["entity_id"] == "rtdetr_v2"
    assert fields["rtdetr_preds"]["entity_type"] == "model"
    assert fields["sam_preds"]["entity_id"] == "sam2"

    # Verify provenance was stamped on the labels
    reloaded = temp_dataset[sid]
    det = reloaded["rtdetr_preds"].detections[0]
    assert det.get_attribute_value("status") == "auto_unverified"
    assert det.get_attribute_value("model_name") == "rtdetr_v2"
    assert det.get_attribute_value("entity_id") == "rtdetr_v2"

    # Spin up Annotator API with a job allowing ONLY rtdetr_v2
    db_path = tmp_path / "users.db"
    store = UserStore(db_path)
    store.create_user("alvin", "alvinpass", role="annotator")
    job = create_job(
        temp_dataset,
        name="BBox Auto-Label Job",
        task_type="bbox",
        entity_ids=["alvin"],
        autolabel_models=["rtdetr_v2"],
    )

    app = create_app(temp_dataset, store)
    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"username": "alvin", "password": "alvinpass"}).status_code == 200

        # Allowed model works and returns auto_unverified items
        ok_res = client.post(
            f"/api/jobs/{job['job_id']}/samples/{sid}/autolabel",
            json={"model_entity_id": "rtdetr_v2"},
        )
        assert ok_res.status_code == 200
        items = ok_res.json()["items"]
        assert len(items) == 1
        assert items[0]["label"] == "crack"
        assert items[0]["status"] == "auto_unverified"
        assert items[0]["model_name"] == "rtdetr_v2"

        # Unapproved model is blocked (403)
        denied = client.post(
            f"/api/jobs/{job['job_id']}/samples/{sid}/autolabel",
            json={"model_entity_id": "other_model"},
        )
        assert denied.status_code == 403
