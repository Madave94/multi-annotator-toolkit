# a) Diagnostics of Existing Datasets

## Why & When to Use This Workflow

Real-world visual datasets contain ambiguity: objects have unclear boundaries, classes overlap, and annotators — or models — rarely agree on every instance. Looking only at a single set of labels hides where those disagreements happen.

Use this workflow when you **already have** multiple label sets per image (from human annotators, multiple models, or repeated labeling rounds) and want to:
- Quantify how reliably the dataset is annotated (bounding boxes or polygons).
- Pinpoint ambiguous images, difficult classes, and inconsistent raters directly inside FiftyOne.
- Export structured agreement summaries for reporting or guideline refinement.

*(You only need the **Diagnostics Only** FiftyOne plugin install from [README.md](../README.md#installation) for this workflow.)*

---

## Workflow Overview

![Diagnostics Workflow](../assets/workflows/01_diagnostics.svg)

---

## Step-by-Step Walkthrough

### 1. Data Ingestion

Bring your labels into one persistent FiftyOne dataset using whichever path fits your data:

#### Option A — Import a Multi-Annotator COCO JSON (CLI)
If your annotations are stored in a multi-entity COCO file (using `entity_id`/`entity_list` or `rater_id`/`rater_list`, with optional `session_id`), load them into FiftyOne:

```bash
uv run mat-load-coco --dataset my_dataset \
  --labels /path/to/multi_entity_coco.json \
  --images /path/to/images --reset
```
*(Pass `--tasks bbox` or `--tasks segm` to import only one task. By default both are imported.)*

#### Option B — Register Existing FiftyOne Label Fields
If your dataset is **already in FiftyOne** (for example, ground-truth labels alongside predictions from `dataset.apply_model(...)`):
1. Open the dataset in FiftyOne (`uv run mat-analyze --dataset my_dataset`, or launch FiftyOne directly).
2. Press `` ` `` to open the operator menu and run **`MAT: Register Entity Field`**.
3. Pick any `Detections` or `Polylines` field, choose its role (**Human**, **Model**, or **Consensus**), and optionally assign an **Entity ID** and **Session ID**.
4. Repeat for each label field you want to compare.

*(Have `mat-export` JSON files collected on separate machines? See **[Combining exports from multiple devices](02_simple_creation.md#4-save-share--merge-across-devices)** to merge them into one dataset with `mat-import`.)*

> [!TIP]
> Want to try this immediately without your own data? Run `uv run mat-demo --launch` to open a 10-image synthetic demo with three human annotators, a registered model, and two unregistered native prediction fields (`rtdetr_preds`, `sam_preds`).

---

### 2. Calibration & Agreement Analysis

Open your dataset in FiftyOne (`uv run mat-analyze --dataset my_dataset`) and press `` ` `` to open the operator palette:

1. **Threshold Calibration (`Run KαLOS Principled Configuration (τ*)`):**
   - Compares localization similarity metrics (e.g., IoU, GIoU, Boundary IoU) by contrasting observed disagreement ($D_o$) against expected chance disagreement ($D_e$).
   - Recommends the similarity metric and threshold $\tau^*$ that best separates genuine agreement from chance overlap for your dataset.
2. **Run Agreement Analysis (`Run KαLOS IAA Analysis`):**
   - Choose the **task** (`bbox` or `segm`), **similarity function**, and **threshold** (using $\tau^*$ from step 1).
   - **Rater Identity:**
     - *Traceable Entities* — use when the same annotators or models label across images (enables Vitality, Collaboration Matrix, and Multi-Session analysis).
     - *Generic / Anonymous* — use for crowdsourced datasets where rater IDs are not consistent across images.
   - **Optional Advanced Settings:** filter by entity scope (humans only, models, or custom subset), label provenance (`human`, `auto_accepted`, `auto_edited`, `auto_unverified`), enable a **Localization Sensitivity** threshold sweep, or compute **3-tier Multi-Session** inter/intra-agreement.

---

### 3. Interactive Diagnostics & Export

Open the **KαLOS Diagnostics** panel from FiftyOne's panel bar (`+` → *KαLOS Diagnostics*). Use the **View** dropdown to inspect each diagnostic chart:

| View | What It Tells You | Interactive Action |
|---|---|---|
| **Per-Image Agreement ($\alpha$)** | Distribution of agreement scores across all images | Click any bar or drag the slider to filter the FiftyOne grid to low-agreement images |
| **Class Difficulty** | Which object classes cause the most disagreement (Mean vs. Global $\alpha$) | Click any class bar to filter the grid to images containing that class |
| **Localization Sensitivity** | How overall agreement changes as the matching threshold $\tau$ tightens or loosens | Reveals whether disagreement is mostly about box/mask tightness vs. missed/wrong classes |
| **Annotator Vitality** | Leave-one-out impact ($\Delta\alpha$) of each rater *(requires traceable raters & $\ge 3$ raters per image)* | Spots outlier raters or models that pull agreement down |
| **Pairwise Collaboration** | Heatmap of agreement between every pair of raters or models | Highlights who agrees closely (e.g., human vs. model, or subgroup drift) |
| **Multi-Session Consistency** | Per-session inter-agreement and per-rater self-consistency across repeated rounds | Shows whether raters are consistent with themselves over time |

To save numerical summaries for papers or reports, press `` ` `` and run **`Export KαLOS Report`** to write CSV and JSON files to disk.

---

## Other Features

- Want to **create a new multi-annotated dataset** from scratch? See **[b) Simple Data Creation](02_simple_creation.md)**.
- Running repeated annotation rounds over time? See **[g) Multi-Session Studies](07_sessions.md)**.
