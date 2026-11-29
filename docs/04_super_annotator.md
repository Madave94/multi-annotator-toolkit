# d) Super-Annotator Review

> [!IMPORTANT]
> **Prerequisite:** This guide builds on **[b) Simple Data Creation](02_simple_creation.md)**. Set up your `project.yaml`, dataset, admin account, and user accounts there first.

## Why & When to Use This Workflow

Even with clear instructions, annotators and screeners can miss objects, pick the wrong class, or misread an image. Fixing those mistakes after the dataset is already finished is slow and hard to track.

Use **Super-Annotator Review** when you want an experienced reviewer to **check completed work and send items back for revision** before accepting them. It works for **all job types** — **Quality Screening**, **Bounding Boxes**, and **Polygons** — without ever letting reviewers overwrite a rater's work directly.

---

## Workflow Overview

![Super-Annotator Review Workflow](../assets/workflows/04_super_annotator.svg)

---

## Step-by-Step Walkthrough

### 1. Assign Reviewers to a Job

In the web app (`uv run mat-annotate --dataset my_project`), log in as `admin` and open **Admin → Jobs & Progress**:
1. When creating a new job (or editing an existing one) for **Quality Screening**, **Bounding Boxes**, or **Polygons**, select one or more users under **Reviewers**.
2. **Full Review Coverage:** Reviewers can never review their own work. Whenever reviewers are enabled on a job, the toolkit checks that **every assigned rater has at least one other eligible reviewer**. If a rater is also the only reviewer, add a second reviewer or split the job.

---

### 2. Inspect Completed Work & Approve or Reject

Once a rater marks an image complete, it appears automatically in the reviewer's **Review Queue**:
- Reviewers open a **read-only** view of the rater's bounding boxes, polygons, or screening answers.
- If everything looks good, click **Approve**.
- If something needs fixing, click **Reject** and attach structured feedback:
  - **Image-level notes** (e.g., *Missed instance* or a free-text comment — available for screening, boxes, and polygons).
  - **Per-instance issue tags** (e.g., *Wrong class*, *Too small*, *False positive* — available for bounding boxes and polygons by clicking the specific shape).

---

### 3. Revise & Re-Submit

Rejected images are automatically flagged back in the original rater's queue under **My Jobs**:
- The rater sees the reviewer's comment and any flagged shapes highlighted on the image.
- They adjust their labels or screening answers and click **Mark Complete** again.
- The updated image re-enters the reviewer's queue until it is approved.

Admins can monitor approved, rejected, and pending counts live under **Admin → Jobs & Progress**.

---

### 4. Customize Feedback Reasons *(Optional)*

Default feedback chips are built in, or you can define your own in `project.yaml` and re-run `uv run mat-config --dataset my_project --config project.yaml`:

```yaml
review_reasons:
  instance:
    - Localization faulty
    - Wrong class
    - False positive
    - Duplicate
  image:
    - Missed instance
    - Wrong screening answer
```

---

## Other Features

- **Screen raw images before labeling**: see **[c) Quality Screening](03_quality_screening.md)**.
- **Filter image subsets & edit running jobs**: see **[e) Filtering & Job Management](05_filtering_and_jobs.md)**.
- **Speed up labeling with model suggestions**: see **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**.
- **Measure annotator agreement in FiftyOne**: see **[a) Diagnostics of Existing Datasets](01_diagnostics.md)**.
