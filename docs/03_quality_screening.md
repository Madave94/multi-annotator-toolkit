# c) Quality Screening

> [!IMPORTANT]
> **Prerequisite:** This guide builds on **[b) Simple Data Creation](02_simple_creation.md)**. Complete that setup first so you already have a `project.yaml`, a FiftyOne dataset, an admin account, and annotator accounts ready.

## Why & When to Use This Workflow

Real-world image collections rarely arrive clean. They often include blurry shots, bad lighting, blocked views, or irrelevant scenes. Asking annotators to draw bounding boxes or polygons on unusable images wastes hours and adds noise to your dataset.

Use **Quality Screening** when you want to **triage raw images before labeling**. One or more screeners quickly answer a short set of image-level questions in the browser, you check where they agree or disagree, and you send **only the usable images** forward to bounding-box or polygon jobs.

---

## Workflow Overview

![Quality Screening Workflow](../assets/workflows/03_quality_screening.svg)

---

## Step-by-Step Walkthrough

### 1. Define Your Screening Questions

Add a `screening_schema` section to your existing `project.yaml`. You can mix four question types: yes/no (`bool`), single-choice (`choice`), multi-select (`multi_choice`), and numeric (`number`):

```yaml
dataset: my_project
images_dir: ./images
classes:
  - crack
  - rebar
  - spalling

screening_schema:
  - key: usable
    label: Usable for Annotation
    type: bool
    default: true
  - key: quality
    label: Image Quality
    type: choice
    options: [good, acceptable, poor]
    default: good
  - key: issues
    label: Visible Issues
    type: multi_choice
    options: [blurry, dark, occluded]
  - key: gsd
    label: Ground Sampling Distance (mm/px)
    type: number
    min: 0.0
    step: 0.1
```

Sync the updated config to your dataset:

```bash
uv run mat-config --dataset my_project --config project.yaml
```
*(Existing images and labels are kept intact. You can inspect the active questions anytime under **Admin → Project Schema**.)*

---

### 2. Assign a Quality Screening Job

In the web app (`uv run mat-annotate --dataset my_project`), log in as `admin`:
1. Open **Admin → Jobs & Progress**.
2. Enter a job name (for example `batch1_screening`) and choose **Quality Screening** as the task type.
3. Select the images to screen, pick one or more screeners (assigning 2–3 screeners to the same images lets you measure agreement), and click **Create Job**.

---

### 3. Screen Images in the Browser

Each screener logs in with their own account and opens their screening job under **My Jobs**:
- They see **only their own queue and their own answers**.
- They can zoom and pan to inspect image details, answer the questions on the side panel, and click **Save & Next** (or press `Enter`) to move through the queue quickly.
- Every screener's answers are stored separately — nothing is overwritten.

---

### 4. Inspect Agreement & Disagreements in FiftyOne *(Optional)*

When multiple people screen the same images, you can inspect how well they agree before deciding which images to keep:

```bash
uv run mat-analyze --dataset my_project
```

Open the **Quality Screening Diagnostics** panel in FiftyOne:
- **Agreement per question:** See exact agreement and Krippendorff's alpha for each question. Click any bar to immediately filter the image grid to the images where screeners disagreed.
- **Coverage & overlap:** Check how many screeners have rated each image (`0`, `1`, `2`, `3+`) and which pairs of screeners share images. Click any bar or matrix cell to inspect those exact images.
- **Export tables:** Run the **Export Screening Report** action in the panel to save clean CSV summaries for papers or team review.

---

### 5. Send Only Good Images to Labeling

Back in the web app under **Admin → Jobs & Progress**, create your bounding-box or polygon labeling job using the **Screening Consensus** filter:
1. Choose a screening question (for example `usable`), a target value (`true`), and a consensus rule (such as **Majority** or **Unanimous**).
2. The image list updates live to show only the images that passed screening.
3. Pick your annotators and click **Create Job**. Blurry or unusable images are skipped automatically.

---

## Other Features

- **Filter subsets in more detail** (by folder, tags, or annotator coverage): see **[e) Filtering & Job Management](05_filtering_and_jobs.md)**.
- **Add quality control after labeling**: see **[d) Super-Annotator Review](04_super_annotator.md)**.
- **Speed up labeling with model suggestions**: see **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**.
