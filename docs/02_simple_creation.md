# b) Simple Data Creation

## Why & When to Use This Workflow

Collecting independent labels from multiple people is often slowed down by complicated setup, file conflicts, or annotators seeing each other's work.

Use this workflow when you have a folder of images and want to **start human bounding-box or polygon labeling right away**. Each annotator logs into a simple browser workspace, sees only their own assigned images and labels, and saves directly into one shared FiftyOne dataset.

*(This is the minimal base loop. You can add optional steps like [Quality Screening](03_quality_screening.md), [Super-Annotator Review](04_super_annotator.md), or [Auto-Labeling](06_auto_labeling.md) later whenever you need them.)*

---

## Workflow Overview

![Simple Data Creation Workflow](../assets/workflows/02_simple_creation.svg)

---

## Step-by-Step Walkthrough

### 1. Set Up Your Project

Create a small `project.yaml` file pointing to your image folder (subfolders like `train/` and `test/` are picked up automatically) and listing the classes you want to label:

```yaml
dataset: my_project
images_dir: ./images
classes:
  - crack
  - rebar
  - spalling
```

Create the dataset from the command line:

```bash
uv run mat-config --config project.yaml
```
*(If you add more images or classes later, simply run the same command again — existing annotations are never overwritten. For a complete annotated template including optional `class_colors`, `screening_schema`, and `review_reasons`, see [assets/project.yaml](../assets/project.yaml).)*

---

### 2. Create Accounts & Assign a Job

Create an initial admin account once, then start the web app:

```bash
uv run mat-admin create-user --username admin --password <secret> --role admin
uv run mat-annotate --dataset my_project --port 8000
```

Open `http://127.0.0.1:8000` in your browser and log in as `admin`:
1. Go to **Admin → Users** and add accounts for your annotators (for example `alvin`, `simon`, `theodore`).
2. Go to **Admin → Jobs & Progress**, enter a job name, choose **Bounding Boxes** or **Polygons**, select the images, pick the annotators, and click **Create Job**.

---

### 3. Label Independently in the Browser

Each annotator logs in at the same address with their own username and password and opens their job under **My Jobs**:
- Every annotator sees **only their own queue and their own labels**.
- **Drawing & navigating:**
  - Drag to draw a bounding box, or click points to outline a polygon (click an edge to add a point, right-click a point to remove it, press `Enter` to close).
  - Scroll to zoom in/out; press `I` to switch to **Inspect** mode to pan freely (double-click to reset zoom).
  - Click any shape to change its class or delete it; press `Ctrl+Z` (or click **Undo**) to undo.
  - Click **Mark Complete** (or press `Enter`) when finished with an image — including images that legitimately contain no objects — to move to the next one.

As an admin, you can check each annotator's progress live under **Admin → Jobs & Progress**.

---

### 4. Save, Share & Merge Across Devices

Whenever you want a backup or a standard COCO file for training or sharing, export the dataset:

```bash
uv run mat-export --dataset my_project --out backup.json
```

This creates a standard multi-annotator COCO JSON that also keeps your project settings and jobs intact. To restore it on another machine, run:

```bash
uv run mat-import --dataset my_project --input backup.json --images ./images
```

**Combining exports from multiple devices (offline / local labeling):**  
If annotators labeled the same images on separate laptops (each using their own unique username), run `mat-import` once per exported JSON into the **same** `--dataset` name:

```bash
uv run mat-import --dataset my_project --input rater1.json --images ./images
uv run mat-import --dataset my_project --input rater2.json --images ./images
uv run mat-import --dataset my_project --input rater3.json --images ./images
```
*(Add `--dry-run` to preview changes first. If two exports accidentally used the same username, pass `--on-conflict keep-both --rename-suffix r2` to keep both under separate names.)*

---

## Other Features

- **Measure agreement** across your annotators: open FiftyOne (`uv run mat-analyze --dataset my_project`) and follow **[a) Diagnostics of Existing Datasets](01_diagnostics.md)**.
- **Optional add-on workflows:**
  - [c) Quality Screening](03_quality_screening.md) — screen raw images before labeling.
  - [d) Super-Annotator Review](04_super_annotator.md) — have senior reviewers approve or reject labels with feedback.
  - [e) Filtering & Job Management](05_filtering_and_jobs.md) — pick specific image subsets and manage running jobs.
  - [f) Model-Assisted Auto-Labeling](06_auto_labeling.md) — let annotators load model suggestions on demand.
  - [g) Multi-Session Studies](07_sessions.md) — organize repeated annotation rounds over time.
