# f) Model-Assisted Auto-Labeling

> [!IMPORTANT]
> **Prerequisite:** This guide builds on **[b) Simple Data Creation](02_simple_creation.md)**. Set up your `project.yaml`, dataset, admin account, and user accounts there first.

## Why & When to Use This Workflow

Drawing bounding boxes or detailed polygons from scratch on thousands of images is slow. Pre-trained or fine-tuned models (such as YOLO, RT-DETR, or SAM) can often get 80% of the way there, leaving humans to verify and fix the tricky cases.

Use **Model-Assisted Auto-Labeling** when you want to **run any detector or segmenter natively in open-source FiftyOne**, let annotators **load those suggestions on demand**, and **track which labels were human-drawn, accepted, or edited** — without ever mixing unverified predictions into your human ground truth.

---

## Workflow Overview

![Model-Assisted Auto-Labeling Workflow](../assets/workflows/06_auto_labeling.svg)

---

## Step-by-Step Walkthrough

### 1. Run Any Model Natively in FiftyOne

MAT does not lock you into a specific model framework. Run any object detector or segmentation model using **open-source FiftyOne** (`dataset.apply_model`) so its predictions are saved as a standard `Detections` (bounding boxes) or `Polylines` (polygons) field on your dataset:

```python
import fiftyone as fo
import fiftyone.zoo as foz

dataset = fo.load_dataset("my_project")
model = foz.load_zoo_model("faster-rcnn-resnet50-fpn-coco-torch")
dataset.apply_model(model, label_field="faster_rcnn_preds", confidence_thresh=0.5)
```

For more models — including YOLO/Ultralytics, Hugging Face, SAM, or your own custom PyTorch model — see the open-source FiftyOne documentation:
- [FiftyOne Model Zoo](https://docs.voxel51.com/model_zoo/index.html)
- [Applying Models in FiftyOne](https://docs.voxel51.com/user_guide/using_datasets.html#applying-models)

*(No FiftyOne Enterprise license is required — any standard `Detections` or `Polylines` field works.)*

---

### 2. Register the Model Field in FiftyOne

Open your dataset in FiftyOne (`uv run mat-analyze --dataset my_project`), press `` ` `` to open the operator palette, and run **`MAT: Register Entity Field`**:
1. Pick the prediction field you just created (for example `faster_rcnn_preds`).
2. Give it a clean name (for example `faster_rcnn`) and confirm.

MAT keeps the original predictions intact and stamps each label with its model name, confidence score, and initial status (`auto_unverified`). The model is now visible in both the **Admin UI** and **KαLOS Diagnostics**.

---

### 3. Enable the Model on a Labeling Job

In the web app (`uv run mat-annotate --dataset my_project`), log in as `admin` and open **Admin → Jobs & Progress**:
- When creating or editing a **Bounding Boxes** or **Polygons** job, select one or more registered models under **Auto-Label Models** and save.

---

### 4. Load & Review Suggestions in the Browser

In the annotator workspace (**My Jobs**), model predictions are **loaded on demand** rather than forced onto the canvas:
- Annotators can label from scratch, or click **Load Auto-Labels** to pull the model's suggestions onto the current image.
- Each loaded box or polygon can be **Accepted**, **Edited** (resized, reshaped, or re-labeled), or **Rejected / Deleted**.
- Every label automatically records its provenance:
  - `human` — drawn from scratch
  - `auto_unverified` — loaded from a model, not yet reviewed
  - `auto_accepted` — model prediction confirmed by a human
  - `auto_edited` — model prediction adjusted by a human

---

### 5. Compare Models vs. Humans & Export Clean Labels

- **Compare against humans:** Because registered models are treated as entities in FiftyOne, you can include them alongside human annotators in **[a) Diagnostics of Existing Datasets](01_diagnostics.md)** (for example, in the Pairwise Collaboration heatmap).
- **Export verified labels only:** By default `mat-export` saves everything as a full backup. When exporting a clean dataset for model training, pass `--verified-only` to exclude any unreviewed `auto_unverified` predictions:

```bash
uv run mat-export --dataset my_project --out clean_dataset.json --verified-only
```

---

## Other Features

- **Screen raw images before labeling**: see **[c) Quality Screening](03_quality_screening.md)**.
- **Have senior reviewers check completed labels**: see **[d) Super-Annotator Review](04_super_annotator.md)**.
- **Target exact image subsets**: see **[e) Filtering & Job Management](05_filtering_and_jobs.md)**.
- **Run repeated annotation rounds**: see **[g) Multi-Session Studies](07_sessions.md)**.
