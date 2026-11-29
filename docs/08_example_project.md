# Example Project — All Features

## Why & When to Use This Overview

Each guide in `docs/` explains one building block on its own. In a real-world dataset project, however, those pieces don't happen in a rigid line — some run in parallel, diagnostics happen *multiple times* while refining guidelines, and auto-labeling only makes sense once enough clean human data exists.

This page zooms out to show how **all features of the Multi-Annotator Toolkit fit together** across a full dataset campaign, referencing each focused guide where it plugs in.

---

## Overarching Campaign Overview

![Example Project — All Features Workflow](../assets/workflows/08_example_project.svg)

---

## Phase-by-Phase Walkthrough

### Phase 1 — Problem Definition & Draft Guidelines

Start by defining what you want to detect or segment, which image quality criteria matter, and who will annotate:
- Draft **v1 Screening Guidelines** (what makes an image usable vs. blurry/unusable) and **v1 Annotation Guidelines** (class definitions and edge cases).
- Put your classes, screening questions, and image folder into `project.yaml`, create the FiftyOne dataset, and set up your user accounts — see **[b) Simple Data Creation](02_simple_creation.md)** and **[c) Quality Screening](03_quality_screening.md)**.

---

### Phase 2 — Parallel Iterative Guideline Refinement

Before labeling thousands of images, test both guidelines on small, representative pilot batches. These two tracks can run **in parallel**:

- **Screening Track:** Assign a small pilot batch to multiple screeners (**[c) Quality Screening](03_quality_screening.md)**). Open FiftyOne's **Quality Screening Diagnostics** panel to inspect where screeners disagreed, clarify the Screening Guidelines, and repeat until agreement is solid. Optionally enable **[d) Super-Annotator Review](04_super_annotator.md)** on screening jobs.
- **Annotation Track:** Assign a small pilot batch to multiple annotators **without auto-labeling** so nobody is biased by a model (**[b) Simple Data Creation](02_simple_creation.md)**). Run **intermediate KαLOS Diagnostics** (**[a) Diagnostics of Existing Datasets](01_diagnostics.md)**) to uncover confusing classes, boundary ambiguities, and outlier raters. Refine the Annotation Guidelines and optionally run a second round (**[g) Multi-Session Studies](07_sessions.md)**) to verify that both team agreement and rater self-consistency improved.

---

### Phase 3 — Screening & Annotation Campaigns

Once a track's guidelines are stable, scale it up into a full campaign:

- **Full Screening Campaign:** Screen the full raw image pool (**[c) Quality Screening](03_quality_screening.md)**), optionally with **[d) Super-Annotator Review](04_super_annotator.md)**, and filter out unusable images using **Screening Consensus** (**[e) Filtering & Job Management](05_filtering_and_jobs.md)**).
- **Full Annotation Campaign:** Feed only the screened, usable images into bounding-box or polygon jobs (**[b) Simple Data Creation](02_simple_creation.md)**). Use **[e) Filtering & Job Management](05_filtering_and_jobs.md)** to balance coverage (for example, multi-annotating a benchmark/test split while single-annotating bulk batches) and **[d) Super-Annotator Review](04_super_annotator.md)** to catch and revise mistakes live.

---

### Phase 4 — Model-Assisted Auto-Labeling (Once Enough Data Is Gathered)

Once your annotation campaign has gathered enough clean human labels to train or fine-tune a detector/segmenter (or once you have validated a strong pre-trained model against your guidelines):
1. Run the model natively in open-source FiftyOne and register its prediction field via **`MAT: Register Entity Field`** (**[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**).
2. Enable that model on new or edited jobs (**[e) Filtering & Job Management](05_filtering_and_jobs.md)**) so annotators can load suggestions on demand and **Accept**, **Edit**, or **Reject** them.
3. Keep **[d) Super-Annotator Review](04_super_annotator.md)** active to ensure model-assisted labels meet the same quality bar as labels drawn from scratch.

---

### Phase 5 — Final Diagnostics & Dataset Release

When the campaign wraps up:
1. Run final **KαLOS Diagnostics** (**[a) Diagnostics of Existing Datasets](01_diagnostics.md)**) and **Quality Screening Diagnostics** (**[c) Quality Screening](03_quality_screening.md)**) across humans, sessions (**[g) Multi-Session Studies](07_sessions.md)**), and models (**[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**) to export publication-ready CSV/JSON summaries.
2. Export both a full lossless project backup (`mat-export`, **[b) Simple Data Creation](02_simple_creation.md)**) and a clean training release excluding unreviewed model predictions (`--verified-only`, **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**).

---

## Referenced Feature Guides

- **[a) Diagnostics of Existing Datasets](01_diagnostics.md)** — KαLOS agreement analysis & CSV/JSON reports
- **[b) Simple Data Creation](02_simple_creation.md)** — Project setup, accounts, human labeling & backup/restore
- **[c) Quality Screening](03_quality_screening.md)** — Pre-labeling image triage & screening diagnostics
- **[d) Super-Annotator Review](04_super_annotator.md)** — Approve/reject quality control loop for screening & labeling
- **[e) Filtering & Job Management](05_filtering_and_jobs.md)** — Subset filtering, live preview, safe job editing & deletion
- **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)** — Native FiftyOne inference, on-demand suggestions & provenance
- **[g) Multi-Session Studies](07_sessions.md)** — Repeated annotation rounds & self-consistency analysis
