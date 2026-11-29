# e) Filtering & Job Management

> [!IMPORTANT]
> **Prerequisite:** This guide builds on **[b) Simple Data Creation](02_simple_creation.md)**. Set up your `project.yaml`, dataset, admin account, and user accounts there first.

## Why & When to Use This Workflow

Once a dataset grows beyond a small test batch, you rarely want to assign every image to every rater all at once. You might want to label only `train/`, assign a second rater to images that currently have only one label, focus on hard cases you spotted in FiftyOne, or add more images to a job that is already running.

Use **Filtering & Job Management** in the Admin UI to **target exact subsets of images** and **edit or clean up running jobs safely** without risking duplicate assignments or accidental data loss.

---

## Workflow Overview

![Filtering & Job Management Workflow](../assets/workflows/05_filtering_and_jobs.svg)

---

## Step-by-Step Walkthrough

### 1. Filter to the Exact Image Subset

Open **Admin → Jobs & Progress** in the web app (`uv run mat-annotate --dataset my_project`). You can combine any of these filters when creating a job:

- **Folder & Image Tree:** Select or deselect whole folders (such as `train/` or `test/`) or expand a folder to pick individual images. Folders expand on demand so large datasets (10,000+ images) stay fast.
- **FiftyOne Sample Tags:** Browse visually in FiftyOne, tag any subset you care about (for example `hard_cases` or `needs_recheck`), and pick that tag in the Admin UI.
- **Annotator & Screener Coverage:** Filter by minimum/maximum number of screeners or annotators — for example, `max annotators = 0` to find unlabeled images, or `min = 1, max = 1` to assign a second rater for double-annotation.
- **Screening Consensus:** If you ran [Quality Screening](03_quality_screening.md), filter by any screening question using **Majority**, **Minority**, or **Full (Unanimous)** agreement.

As you adjust filters, the **matched image count** updates live. Expand **Preview Matched Images** anytime to check a grid of thumbnails before creating the job.

---

### 2. Create Jobs Without Duplicate Assignments

Every job covers **one task type** (Quality Screening, Bounding Boxes, or Polygons).

Before saving a job, the toolkit checks for overlaps:
- The same rater **cannot** be assigned to the same task on the same image in two different jobs within the same session.
- If an overlap is detected, creation stops immediately and tells you which job and rater conflicted.
- *(If you intentionally want the same rater to re-label the same images in a later round, assign a new session — see **[g) Multi-Session Studies](07_sessions.md)**.)*

---

### 3. Edit a Running Job Safely

Click **Edit** on any job in **Admin → Jobs & Progress** to expand or adjust it while work is underway:
- **What you can change:** Add more images, add more raters, update reviewers, or enable/disable auto-labeling models.
- **What stays locked to protect existing work:**
  - The job's task type and session cannot be changed.
  - Images that already have annotations or screening answers in this job are locked (🔒) and cannot be unchecked.
  - Raters who have already started or completed work in this job cannot be removed.

---

### 4. Delete a Job Without Touching Other Work

If a job was created by mistake or needs to be discarded, click **Delete** on that job:
- Deletion removes **only** that job's assignment tag, its review records, and the annotations or screening answers belonging to that job's `(task, rater, session)`.
- All other jobs, sessions, and raters in the dataset remain completely untouched.

---

## Other Features

- **Screen raw images before filtering**: see **[c) Quality Screening](03_quality_screening.md)**.
- **Add quality control to any job**: see **[d) Super-Annotator Review](04_super_annotator.md)**.
- **Pre-fill labels with model suggestions**: see **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**.
- **Run repeated annotation rounds**: see **[g) Multi-Session Studies](07_sessions.md)**.
