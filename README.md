# Multi-Annotator Toolkit

Real-world visual data is ambiguous, and relying on a single annotator hides errors, subjectivity, and disagreement in your dataset.

The **Multi-Annotator Toolkit** supports multi-annotator projects from initial data selection to agreement analysis. Built on top of [FiftyOne](https://github.com/voxel51/fiftyone), it adds interactive agreement diagnostics ([KαLOS](https://github.com/Madave94/kalos)) and a lightweight web interface for human labeling, model-assisted labeling, and quality review. Everything else — browsing, filtering, model inference, and dataset management — stays natively in FiftyOne.

<p align="center">
  <img src="assets/teaser_noise.png" alt="Noisy Labels" width="300">
</p>

https://github.com/user-attachments/assets/72984a62-b14e-467a-9e1e-fc22937a6b34

## Workflows & Feature Guides

Start with either **core workflow**, then add optional capabilities on demand:

### Core Workflows
- **[a) Diagnostics of Existing Datasets](docs/01_diagnostics.md)** — Bring in existing multi-annotator labels or native FiftyOne predictions, find suitable agreement settings, and uncover hard classes, ambiguous images, and rater reliability.
- **[b) Simple Data Creation](docs/02_simple_creation.md)** — Minimal human labeling loop: define your classes, assign images to annotators, collect independent bounding boxes or polygons, and export the results.

### Optional Additive Features

| Feature | What It Adds to Your Workflow | Guide |
|---|---|---|
| **c) Quality Screening** | Image-level quality screening before labeling, filter/triage images to be used for annotation | [docs/03_quality_screening.md](docs/03_quality_screening.md) |
| **d) Super-Annotator Review** | Dedicated review loop where senior reviewers approve or reject annotations with structured feedback | [docs/04_super_annotator.md](docs/04_super_annotator.md) |
| **e) Filtering & Job Management** | Fine-grained selection to choose images for annotation and screening based on annotation coverage, FiftyOne tags, or screening consensus; edit or safely remove jobs | [docs/05_filtering_and_jobs.md](docs/05_filtering_and_jobs.md) |
| **f) Model-Assisted Auto-Labeling** | Run models natively in FiftyOne to provide label suggestions to raters, expose predictions to annotators on demand, and compare models against humans | [docs/06_auto_labeling.md](docs/06_auto_labeling.md) |
| **g) Multi-Session Studies** | Organize repeated annotation rounds to measure both inter-annotator and intra-annotator consistency over time | [docs/07_sessions.md](docs/07_sessions.md) |

### Example Project — All Features
- **[Full Campaign Walkthrough](docs/08_example_project.md)** — Zoom out to see how all features work together across a real-world dataset campaign: from problem definition and parallel guideline refinement (screening & annotation) to full campaigns, model-assisted auto-labeling once enough data is gathered, intermediate & final diagnostics, and dataset release.

---

## How It Is Organized

Work is split across three focused interfaces sharing **one persistent dataset**:

- **Command Line** — Setting up a project, importing existing datasets, and backing up or combining project datasets.
- **FiftyOne App (Researcher / Admin)** — Visual exploration, subset tagging, running models, and measuring agreement across annotators, models, and quality screenings.
- **Annotator & Admin UI (Operators & Admin)** — Lightweight web app for managing annotators, sessions, and jobs, paired with distraction-free workspaces for image screening, bounding boxes, polygons, auto-label review, and quality control.

---

## Installation

### Diagnostics Only (FiftyOne Plugin — without the Annotator UI)
For existing [FiftyOne](https://docs.voxel51.com/getting_started/install.html) (`>= 1.22.0`) users who want to analyze agreement on existing datasets ([Diagnostics Workflow](docs/01_diagnostics.md)):
```bash
fiftyone plugins download https://github.com/Madave94/multi-annotator-toolkit
fiftyone plugins requirements @madave94/multi_annotator_toolkit --install
```

### Full Toolkit (CLI + Online Annotator & Admin UI + Demo)
Installs FiftyOne, KαLOS, the CLI, and the online Annotator UI automatically via [uv](https://docs.astral.sh/uv/) ([Simple Data Creation](docs/02_simple_creation.md)):
```bash
git clone https://github.com/Madave94/multi-annotator-toolkit.git
cd multi-annotator-toolkit
uv sync
```

<details>
<summary><strong>Quick Demo Run (FiftyOne + Annotator UI)</strong></summary>

```bash
# 1. Build a small synthetic demo dataset and launch FiftyOne
uv run mat-demo --launch

# 2. Create an admin & annotator account (matching a demo rater: alvin, simon, or theodore) and launch the UI
uv run mat-admin create-user --username admin --password admin --role admin
uv run mat-admin create-user --username alvin --password alvin --role annotator
uv run mat-annotate --dataset mat_demo --port 8000
```
*(For the multi-session demo, run `uv run mat-demo --dataset mat_demo_sessions --sessions --launch`.)*

</details>

---

<details>
<summary><strong>Deployment Notes (Example Linux + HTTPS Setup)</strong></summary>

You can host the Annotator UI however fits your infrastructure (local network, lab VM, university server, or container). Two general guidelines apply to any online setup:

1. **Serve the Annotator UI behind HTTPS:** Bind `mat-annotate` to `127.0.0.1` with a persistent `MAT_SECRET_KEY` and `--secure-cookie`, and put your preferred HTTPS reverse proxy (e.g., Caddy, nginx, or Apache) in front of it.
2. **Keep FiftyOne private:** Run `mat-analyze` on localhost only and access it over an SSH tunnel or VPN rather than exposing it publicly.

**Example Linux setup (`systemd` + Caddy):**
- **Annotator UI (`mat-annotate`):** Run as a `systemd` service under your existing non-root user (or a locked `--system` / `nologin` service account) so it starts on boot and shares the same FiftyOne database:
  ```bash
  export MAT_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
  uv run mat-annotate --dataset my_project --users-db /path/to/users.db \
    --host 127.0.0.1 --port 8000 --secure-cookie
  ```
- **HTTPS reverse proxy (example `Caddyfile`):**
  ```caddy
  annotate.example.com {
      reverse_proxy 127.0.0.1:8000
  }
  ```
- **Private FiftyOne diagnostics (SSH tunnel):**
  ```bash
  # On the server:
  uv run mat-analyze --dataset my_project --port 5151 --remote
  # Locally:
  ssh -L 5151:127.0.0.1:5151 <user>@<server>
  ```
- **Periodic backups (optional):** Schedule `uv run mat-export --dataset my_project --out backup.json` via `cron` or a `systemd` timer.

</details>

<details>
<summary><strong>Legacy Version (WACV 2025 Paper — <code>v0.5.5</code>)</strong></summary>

The earlier `v0.5.5` release focused on mmAP convergence and variation analysis for the WACV 2025 paper. Starting with `v0.6.0`, the toolkit shifts toward practical, applied multi-annotator workflows and KαLOS.

To reproduce the WACV 2025 paper:
```bash
fiftyone plugins download Madave94/multi-annotator-toolkit/v0.5.5
```

</details>

## References

- **KαLOS (CVPR 2026):** Tschirschwitz, D. & Rodehorst, V. *"KαLOS finds Consensus: A Meta-Algorithm for Evaluating Inter-Annotator Agreement in Complex Vision Tasks"*, CVPR 2026. ([arXiv:2603.27197](https://arxiv.org/abs/2603.27197))
- **Label Convergence (WACV 2025):** Tschirschwitz, D. & Rodehorst, V. *"Label Convergence: Defining an Upper Performance Bound in Object Recognition through Contradictory Annotations"*, WACV 2025. ([arXiv:2409.09412](https://arxiv.org/abs/2409.09412))

## Funding

Funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – 556314568.
