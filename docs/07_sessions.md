# g) Multi-Session Studies

> [!IMPORTANT]
> **Prerequisite:** This guide builds on **[b) Simple Data Creation](02_simple_creation.md)**. Set up your `project.yaml`, dataset, admin account, and user accounts there first.

## Why & When to Use This Workflow

Measuring agreement *between* different annotators tells you how closely a team agrees — but what if you also want to know how consistent each person is **with themselves over time**, or whether updating your guidelines actually improved team agreement?

Normally, the toolkit blocks assigning the same rater to the same images twice so earlier labels are never overwritten. **Sessions** give each annotation round its own clean slot, letting the same raters re-label the same images across multiple rounds while storing every round separately.

---

## Workflow Overview

![Multi-Session Studies Workflow](../assets/workflows/07_sessions.svg)

---

## Step-by-Step Walkthrough

### 1. Define Your Sessions

In the web app (`uv run mat-annotate --dataset my_project`), log in as `admin` and open **Admin → Sessions**:
- Create a named session for each planned round — for example:
  - `s1` — *"Initial labeling round"*
  - `s2` — *"Repeat round (2 weeks later / after guideline update)"*

*(Sessions are optional. If you only run one round, you can leave the session blank.)*

---

### 2. Assign Jobs to Each Session

Open **Admin → Jobs & Progress** and create your Bounding Box or Polygon jobs:
1. For Round 1, pick `s1` in the **Session** dropdown, select your images and raters, and click **Create Job**.
2. Later, for Round 2, pick `s2` in the **Session** dropdown and assign the same raters to the same images (or a chosen subset).

Because the session ID differs, the duplicate-assignment guard allows the second round while keeping `s1` and `s2` completely separate in the dataset.

---

### 3. Label Each Round Independently

When raters open their Round 2 (`s2`) job under **My Jobs**, they start from a clean canvas and do **not** see their earlier `s1` labels. Every label is stored under its `(rater, session)` pair with zero overwrites.

---

### 4. Inspect Multi-Session Consistency in FiftyOne

Open your dataset in FiftyOne (`uv run mat-analyze --dataset my_project`) and open the **KαLOS Diagnostics** panel → **Multi-Session Consistency** view:

- **Tier 1 — Overall Agreement:** Agreement across all raters and sessions combined.
- **Tier 2 — Per-Session Agreement:** Inter-annotator agreement inside `s1` compared to `s2` (useful for checking whether team agreement improved after refining guidelines).
- **Tier 3 — Rater Self-Consistency:** Intra-annotator agreement for each individual rater comparing their own `s1` vs. `s2` labels.

*(All session metadata and per-session labels are preserved automatically when backing up with `mat-export` and restoring with `mat-import`.)*

---

## Other Features

- **Explore all KαLOS diagnostic views**: see **[a) Diagnostics of Existing Datasets](01_diagnostics.md)**.
- **Screen raw images before labeling**: see **[c) Quality Screening](03_quality_screening.md)**.
- **Add reviewer approval to any round**: see **[d) Super-Annotator Review](04_super_annotator.md)**.
- **Filter subsets & manage running jobs**: see **[e) Filtering & Job Management](05_filtering_and_jobs.md)**.
- **Pre-fill labels with model suggestions**: see **[f) Model-Assisted Auto-Labeling](06_auto_labeling.md)**.
