"""Generate publication-style SVG workflow diagrams for Multi-Annotator Toolkit docs.

Uses `drawsvg` for crisp boxes, uniform Times New Roman labels, and orthogonal arrows,
and `svgutils` to load, scale, and place reusable vector components from `assets/components/`.

Usage:
    uv run python scripts/build_workflow_svgs.py
"""

from __future__ import annotations

from pathlib import Path

import drawsvg as draw
import svgutils.compose as sc
import svgutils.transform as st

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPONENTS_DIR = REPO_ROOT / "assets" / "components"
OUTPUT_DIR = REPO_ROOT / "assets" / "workflows"

# --- Publication Color Palette (GEMINI.md) ---
PRIMARY = "#336B87"      # Navy
SECONDARY = "#4F85A0"    # Light Blue
SUPPORT = "#3E464B"      # Dark Slate (phase headers, structural borders)
PRIMARY_C = "#B5854A"    # Beige (Super-Annotator / Reviewer)
SECONDARY_C = "#F59927"  # Light Orange (Ingestion / highlight frame)
SUPPORT_C = "#75644D"    # Brown (arrows / connectors)
ACCENT = "#763626"       # Autumn Red (Reject / Researcher)
OKAY_ACCENT = "#A9FC6D"  # Bright Green (Approve)

BG0 = "#FFFFFF"          # Pure white canvas
BG1 = "#F7F7F7"          # Very light grey (label boxes)
BG2 = "#F0F4F7"          # Pale cool grey-blue (cool card tint)
BG3 = "#FAF8F5"          # Pale linen (warm card tint)

FONT_FAMILY = "Times New Roman, Times, serif"
FONT_SIZE = 16           # Uniform font size across all labels

# Canonical icon legend catalog: filename -> (default label, icon_w, icon_h)
LEGEND_CATALOG: dict[str, tuple[str, float, float]] = {
    "admin.svg": ("Admin", 30, 36),
    "admin+pen.svg": ("Edit Job", 36, 34),
    "circle.svg": ("Repeat Loop", 30, 30),
    "cross_no.svg": ("Reject / Skip", 30, 30),
    "database.svg": ("Dataset", 28, 34),
    "doc.svg": ("Draft Guidelines", 28, 34),
    "doc+okay.svg": ("Final Guidelines", 32, 34),
    "doc+search.svg": ("Refine Guidelines", 32, 34),
    "gear.svg": ("Config", 32, 32),
    "image+magnifier.svg": ("Inspect", 36, 32),
    "json_coco.svg": ("COCO JSON", 42, 26),
    "meta_tag.svg": ("Tags / Field", 28, 34),
    "monitor+img.svg": ("FiftyOne App", 38, 30),
    "rater.svg": ("Rater", 30, 36),
    "rater+pen.svg": ("Annotator", 36, 32),
    "rater+tag.svg": ("Screener", 38, 34),
    "reviewer.svg": ("Super-Annotator", 30, 36),
    "speech.svg": ("Feedback", 34, 28),
    "table.svg": ("CSV / JSON", 32, 32),
    "terminal.svg": ("CLI", 36, 28),
    "tic_okay.svg": ("Approve / Done", 30, 30),
    "web_ui.svg": ("Web UI", 38, 30),
}


class WorkflowDiagram:
    """Clean grid/layout helper built on `drawsvg` (shapes/text/arrows) + `svgutils` (components)."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.drawing = draw.Drawing(width, height)
        self._bg_rect = draw.Rectangle(0, 0, width, height, fill=BG0)
        self.drawing.append(self._bg_rect)
        self.components: list[sc.Element] = []
        self.placed_icons: list[str] = []

        # Tip at (0, 0) with refX=0 so arrowhead terminates exactly at the line endpoint
        self._arrow_marker = draw.Marker(-1.0, -0.5, 0.0, 0.5, scale=5.5, orient="auto", refX=0, refY=0)
        self._arrow_marker.append(draw.Lines(-1.0, 0.45, -1.0, -0.45, 0.0, 0.0, fill=SUPPORT_C, close=True))

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = BG1,
        stroke: str | None = None,
        stroke_width: float = 3.5,
    ) -> None:
        kwargs = {"fill": fill}
        if stroke:
            kwargs["stroke"] = stroke
            kwargs["stroke_width"] = stroke_width
        self.drawing.append(draw.Rectangle(x, y, w, h, **kwargs))

    def text(
        self,
        cx: float,
        cy: float,
        label: str,
        *,
        fill: str = "#000000",
        line_step: float = 19.0,
    ) -> None:
        """Render optically centered single- or multi-line Times New Roman text."""
        lines = label.split("\n")
        n = len(lines)
        # Optical vertical center offset for Times New Roman (+1.5px with dominant-baseline="middle")
        start_y = cy + 1.5 - (n - 1) * line_step / 2.0
        for idx, line in enumerate(lines):
            self.drawing.append(
                draw.Text(
                    line,
                    FONT_SIZE,
                    cx,
                    start_y + idx * line_step,
                    font_family=FONT_FAMILY,
                    fill=fill,
                    text_anchor="middle",
                    dominant_baseline="middle",
                )
            )

    def phase_header(self, x: float, y: float, w: float, h: float, label: str) -> None:
        self.box(x, y, w, h, fill=SUPPORT)
        self.text(x + w / 2, y + h / 2, label, fill="#FFFFFF")

    def label_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        *,
        bg: str = BG1,
        border: str | None = None,
        border_width: float = 3.5,
    ) -> None:
        self.box(x, y, w, h, fill=bg, stroke=border, stroke_width=border_width)
        self.text(x + w / 2, y + h / 2, label)

    def arrow(self, *points: tuple[float, float], dashed: bool = False) -> None:
        flat = [coord for pt in points for coord in pt]
        kwargs: dict = {
            "fill": "none",
            "stroke": SUPPORT_C,
            "stroke_width": 2.2,
            "stroke_linejoin": "round",
            "marker_end": self._arrow_marker,
        }
        if dashed:
            kwargs["stroke_dasharray"] = "6,4"
        self.drawing.append(draw.Lines(*flat, **kwargs))

    def place(
        self, filename: str, x: float, y: float, max_w: float, max_h: float, *, track: bool = True
    ) -> None:
        """Load an SVG component from `assets/components/`, scale to fit, and center in (x, y, max_w, max_h)."""
        path = COMPONENTS_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Component SVG not found: {path}")
        if track:
            self.placed_icons.append(filename)

        # Read natural viewBox width/height so scaling is exact regardless of mm/pt/px units
        svg_root = st.fromfile(str(path)).root
        vb = svg_root.attrib.get("viewBox")
        if vb:
            _, _, nat_w, nat_h = (float(v) for v in vb.split())
        else:
            nat_w = float(svg_root.attrib.get("width", "100").rstrip("pxmmpt"))
            nat_h = float(svg_root.attrib.get("height", "100").rstrip("pxmmpt"))

        scale = min(max_w / nat_w, max_h / nat_h)
        dx = x + (max_w - nat_w * scale) / 2.0
        dy = y + (max_h - nat_h * scale) / 2.0
        self.components.append(sc.SVG(str(path)).scale(scale).move(dx, dy))

    def draw_auto_legend(self, leg_y: float, overrides: dict[str, str] | None = None) -> None:
        """Build a 1- or 2-row legend matching the exact non-plot icons placed in this diagram."""
        label_overrides = overrides or {}
        used = [f for f in dict.fromkeys(self.placed_icons) if not f.startswith("kalos_")]
        items: list[tuple[str, str, float, float]] = []
        for fname in used:
            if fname not in LEGEND_CATALOG:
                raise KeyError(f"Icon {fname!r} placed in diagram but missing from LEGEND_CATALOG.")
            default_lbl, iw, ih = LEGEND_CATALOG[fname]
            items.append((fname, label_overrides.get(fname, default_lbl), iw, ih))

        if len(items) <= 6:
            n_rows = 1
        elif len(items) <= 12:
            n_rows = 2
        else:
            n_rows = 3
        rows: list[list[tuple[str, str, float, float]]] = []
        start = 0
        for r in range(n_rows):
            size = (len(items) - start + (n_rows - r) - 1) // (n_rows - r)
            rows.append(items[start : start + size])
            start += size
        leg_h = 66.0 if n_rows == 1 else (122.0 if n_rows == 2 else 178.0)

        # Adjust canvas height cleanly so 1-row and 2-row legends always have uniform bottom margin
        new_h = leg_y + leg_h + 18.0
        self.height = new_h
        self.drawing.height = new_h
        self.drawing.view_box = (0, 0, self.width, new_h)
        self._bg_rect.args["height"] = new_h

        leg_x, leg_w, title_w = 20.0, self.width - 40.0, 104.0
        self.box(leg_x, leg_y, leg_w, leg_h, fill=BG0, stroke=SUPPORT, stroke_width=2.5)
        self.phase_header(leg_x, leg_y, title_w, leg_h, "Legend")

        row_h = leg_h / len(rows)
        for r_idx, row in enumerate(rows):
            row_top = leg_y + r_idx * row_h
            item_widths = [(iw, ih, max(54.0, len(lbl) * 8.6 + 18.0)) for _, lbl, iw, ih in row]
            total_w = sum(iw + 6.0 + lw for iw, _, lw in item_widths)
            gap_x = (leg_w - title_w - total_w) / (len(row) + 1)
            cursor_x = leg_x + title_w + gap_x
            for (fname, lbl, iw, ih), (_, _, lbl_w) in zip(row, item_widths):
                self.place(fname, cursor_x, row_top + (row_h - ih) / 2.0, iw, ih, track=False)
                self.label_box(cursor_x + iw + 6.0, row_top + (row_h - 34.0) / 2.0, lbl_w, 34.0, lbl)
                cursor_x += iw + 6.0 + lbl_w + gap_x

    def save(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Render drawsvg background layer into svgutils and stack all SVG components cleanly
        base_fig = st.fromstring(self.drawing.as_svg())
        base_el = sc.Element(base_fig.getroot().root)
        fig = sc.Figure(f"{self.width:.0f}px", f"{self.height:.0f}px", base_el, *self.components)
        fig.save(str(out_path))
        return out_path


def build_01_diagnostics() -> Path:
    """Workflow (a): Diagnostics of Existing Datasets."""
    d = WorkflowDiagram(1180, 870)

    # 1. Top Phase Strip (3 phases connected left -> right)
    col_w, gap = 340, 60
    x1, x2, x3 = 20, 20 + col_w + gap, 20 + 2 * (col_w + gap)
    ph_y, ph_h, sub_h = 20, 56, 36

    d.phase_header(x1, ph_y, col_w, ph_h, "1. Data Ingestion")
    d.label_box(x1, ph_y + 70, col_w, sub_h, "Multi-Annotator COCO (CLI)", border=SECONDARY_C)
    d.label_box(x1, ph_y + 118, col_w, sub_h, "Native FiftyOne Fields", border=SECONDARY_C)

    d.phase_header(x2, ph_y, col_w, ph_h, "2. Calibration & Analysis")
    d.label_box(x2, ph_y + 70, col_w, sub_h, "Threshold Calibration (τ*)", border=SECONDARY)
    d.label_box(x2, ph_y + 118, col_w, sub_h, "Agreement Analysis (KαLOS)", border=SECONDARY)

    d.phase_header(x3, ph_y, col_w, ph_h, "3. Interactive Diagnostics")
    d.label_box(x3, ph_y + 70, col_w, sub_h, "Diagnostics Panel", border=PRIMARY)
    d.label_box(x3, ph_y + 118, col_w, sub_h, "Inspect Grid & Export Report", border=PRIMARY)

    mid_ph = ph_y + ph_h / 2
    d.arrow((x1 + col_w + 4, mid_ph), (x2 - 4, mid_ph))
    d.arrow((x2 + col_w + 4, mid_ph), (x3 - 4, mid_ph))

    # 2. Expanded Workflow Panels Below (y = 200 .. 765)
    py, ph = 200, 565

    # --- Panel 1: Data Ingestion (Orange frame) ---
    p1_x, p1_w = 20, 290
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)

    # Option A: Load COCO via CLI
    d.box(p1_x + 24, py + 18, p1_w - 40, 158, fill=BG3)
    d.place("json_coco.svg", p1_x + 42, py + 34, 92, 54)
    d.place("terminal.svg", p1_x + 162, py + 34, 82, 54)
    d.label_box(p1_x + 34, py + 102, p1_w - 60, 56, "Option A: Import COCO\nvia Command Line")

    # Option B: Register Native FiftyOne Field
    d.box(p1_x + 24, py + 194, p1_w - 40, 158, fill=BG2)
    d.place("monitor+img.svg", p1_x + 50, py + 210, 82, 56)
    d.place("meta_tag.svg", p1_x + 170, py + 208, 62, 60)
    d.label_box(p1_x + 34, py + 278, p1_w - 60, 56, "Option B: Register Existing\nFiftyOne Labels")

    # Both options converge into the FiftyOne Dataset
    db_cx = p1_x + p1_w / 2
    d.arrow((p1_x + 24, py + 97), (p1_x + 11, py + 97), (p1_x + 11, py + 434), (db_cx - 38, py + 434))
    d.arrow((db_cx, py + 352), (db_cx, py + 394))

    d.place("database.svg", db_cx - 32, py + 400, 64, 72)
    d.label_box(p1_x + 36, py + 486, p1_w - 72, 54, "Unified FiftyOne\nDataset")

    # --- Panel 2: Calibration & Analysis (Light Blue frame) ---
    p2_x, p2_w = 345, 290
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 434), (p2_x - 18, py + 434), (p2_x - 18, py + 76), (p2_x - 3, py + 76))

    d.place("admin.svg", p2_x + 56, py + 24, 62, 72)
    d.place("monitor+img.svg", p2_x + 144, py + 32, 84, 60)
    d.label_box(p2_x + 32, py + 106, p2_w - 64, 36, "Open in FiftyOne App")

    d.arrow((p2_x + p2_w / 2, py + 142), (p2_x + p2_w / 2, py + 178))

    d.box(p2_x + 18, py + 182, p2_w - 36, 174, fill=BG2)
    d.place("kalos_distribution_clean.svg", p2_x + 26, py + 190, p2_w - 52, 108)
    d.label_box(p2_x + 28, py + 306, p2_w - 56, 40, "Threshold Calibration (τ*)")

    d.arrow((p2_x + p2_w / 2, py + 356), (p2_x + p2_w / 2, py + 390))

    d.box(p2_x + 18, py + 394, p2_w - 36, 150, fill=BG3)
    d.label_box(p2_x + 30, py + 408, p2_w - 60, 40, "Run Agreement Analysis")
    d.label_box(
        p2_x + 30,
        py + 458,
        p2_w - 60,
        72,
        "Traceable / Anonymous Raters\nHuman vs. Model · Multi-Session",
        bg=BG0,
        border=BG1,
        border_width=1.5,
    )

    # --- Panel 3: Interactive Diagnostics & Outputs (Navy frame) ---
    p3_x, p3_w = 670, 490
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + 468), (p3_x - 18, py + 468), (p3_x - 18, py + 210), (p3_x - 3, py + 210))

    vignettes = [
        ("kalos_agreement_dist_clean.svg", "Per-Image\nAgreement (α)"),
        ("kalos_class_difficulty_clean.svg", "Class\nDifficulty"),
        ("kalos_sensitivity_clean.svg", "Localization\nSensitivity"),
        ("kalos_vitality_clean.svg", "Annotator\nVitality"),
        ("kalos_heatmap_clean.svg", "Pairwise\nCollaboration"),
        ("kalos_self_consistency_clean.svg", "Multi-Session\nConsistency"),
    ]
    cell_w, cell_h, gx, gy = 144, 162, 14, 14
    grid_x0, grid_y0 = p3_x + 15, py + 18
    for idx, (svg_file, caption) in enumerate(vignettes):
        row, col = divmod(idx, 3)
        cx = grid_x0 + col * (cell_w + gx)
        cy = grid_y0 + row * (cell_h + gy)
        d.box(cx, cy, cell_w, cell_h, fill=BG2)
        d.place(svg_file, cx + 6, cy + 6, cell_w - 12, 102)
        d.label_box(cx + 6, cy + 112, cell_w - 12, 44, caption)

    grid_bottom = grid_y0 + 2 * cell_h + gy
    out_y = grid_bottom + 40
    left_cx, right_cx = p3_x + 130, p3_x + p3_w - 130

    d.arrow((left_cx, grid_bottom + 4), (left_cx, out_y - 2))
    d.arrow((right_cx, grid_bottom + 4), (right_cx, out_y - 2))

    d.place("image+magnifier.svg", left_cx - 32, out_y + 2, 64, 54)
    d.label_box(left_cx - 104, out_y + 64, 208, 52, "Click Plot to Filter\nSamples in Grid")

    d.place("table.svg", right_cx - 32, out_y + 2, 64, 54)
    d.label_box(right_cx - 104, out_y + 64, 208, 52, "Export Summary\n(CSV / JSON)")

    # 3. Bottom Legend Strip (auto-matched 1:1 to every non-plot icon used in this diagram)
    d.draw_auto_legend(
        784,
        overrides={
            "admin.svg": "Researcher",
            "meta_tag.svg": "Register Field",
            "image+magnifier.svg": "Filter Grid",
            "table.svg": "Report",
        },
    )

    return d.save(OUTPUT_DIR / "01_diagnostics.svg")


def build_02_simple_creation() -> Path:
    """Workflow (b): Simple Data Creation (minimal human labeling loop)."""
    d = WorkflowDiagram(1180, 840)

    # 1. Top Phase Strip (4 phases connected left -> right)
    col_w, gap = 250, 46.6
    xs = [20 + i * (col_w + gap) for i in range(4)]
    ph_y, ph_h, sub_h = 20, 56, 36

    phases = [
        ("1. Project Setup", "Configure project.yaml", "Sync Images & Classes", SECONDARY_C),
        ("2. Users & Jobs", "Launch Web UI & Admin", "Create Raters & Job", SECONDARY_C),
        ("3. Human Labeling", "Independent Workspaces", "Bounding Boxes / Polygons", SECONDARY),
        ("4. Export & Backup", "Export COCO + Project", "Optional: Diagnostics", PRIMARY),
    ]
    for x, (title, sub1, sub2, border) in zip(xs, phases):
        d.phase_header(x, ph_y, col_w, ph_h, title)
        d.label_box(x, ph_y + 70, col_w, sub_h, sub1, border=border)
        d.label_box(x, ph_y + 118, col_w, sub_h, sub2, border=border)

    mid_ph = ph_y + ph_h / 2
    for i in range(3):
        d.arrow((xs[i] + col_w + 4, mid_ph), (xs[i + 1] - 4, mid_ph))

    # 2. Expanded Workflow Panels Below (y = 200 .. 735)
    py, ph = 200, 535

    # --- Panel 1: Project Setup & Admin (Orange frame) ---
    p1_x, p1_w = 20, 355
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)

    # CLI Setup card
    d.box(p1_x + 18, py + 18, p1_w - 36, 152, fill=BG3)
    d.place("gear.svg", p1_x + 76, py + 32, 62, 58)
    d.place("terminal.svg", p1_x + 200, py + 34, 82, 54)
    d.label_box(p1_x + 30, py + 102, p1_w - 60, 54, "Initialize Dataset & Admin\n(project.yaml via CLI)")

    d.arrow((p1_cx, py + 170), (p1_cx, py + 202))

    # Shared Dataset
    d.place("database.svg", p1_cx - 32, py + 208, 64, 70)
    d.label_box(p1_x + 58, py + 286, p1_w - 116, 40, "Unified FiftyOne Dataset")

    d.arrow((p1_cx, py + 326), (p1_cx, py + 356))

    # Admin UI card
    d.box(p1_x + 18, py + 362, p1_w - 36, 154, fill=BG2)
    d.place("admin.svg", p1_x + 74, py + 374, 58, 66)
    d.place("web_ui.svg", p1_x + 196, py + 378, 84, 58)
    d.label_box(p1_x + 30, py + 448, p1_w - 60, 54, "Admin UI: Create Raters\n& Assign Labeling Job")

    # --- Panel 2: Independent Multi-Rater Labeling (Light Blue frame) ---
    p2_x, p2_w = 410, 375
    p2_cx = p2_x + p2_w / 2
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 438), (p2_x - 18, py + 438), (p2_x - 18, py + 84), (p2_x - 3, py + 84))

    # Top Workspace Header
    d.box(p2_x + 18, py + 18, p2_w - 36, 128, fill=BG2)
    d.place("web_ui.svg", p2_cx - 46, py + 28, 92, 58)
    d.label_box(p2_x + 38, py + 94, p2_w - 76, 40, "Online Annotator Workspace")

    # Split to two independent rater lanes
    lane_w = 160
    l1_x, l2_x = p2_x + 18, p2_x + p2_w - 18 - lane_w
    l1_cx, l2_cx = l1_x + lane_w / 2, l2_x + lane_w / 2
    lane_y, lane_h = py + 182, 168

    d.arrow((p2_cx, py + 146), (p2_cx, py + 164), (l1_cx, py + 164), (l1_cx, lane_y - 2))
    d.arrow((p2_cx, py + 146), (p2_cx, py + 164), (l2_cx, py + 164), (l2_cx, lane_y - 2))

    d.box(l1_x, lane_y, lane_w, lane_h, fill=BG3)
    d.place("rater+pen.svg", l1_cx - 38, lane_y + 14, 76, 68)
    d.label_box(l1_x + 10, lane_y + 92, lane_w - 20, 62, "Rater 1\nOwn Queue &\nIsolated Labels")

    d.box(l2_x, lane_y, lane_w, lane_h, fill=BG3)
    d.place("rater+pen.svg", l2_cx - 38, lane_y + 14, 76, 68)
    d.label_box(l2_x + 10, lane_y + 92, lane_w - 20, 62, "Rater 2 ... N\nOwn Queue &\nIsolated Labels")

    # Converge to Mark Complete
    done_y = py + 392
    d.arrow((l1_cx, lane_y + lane_h), (l1_cx, py + 372), (p2_cx, py + 372), (p2_cx, done_y - 2))
    d.arrow((l2_cx, lane_y + lane_h), (l2_cx, py + 372), (p2_cx, py + 372), (p2_cx, done_y - 2))

    d.box(p2_x + 18, done_y, p2_w - 36, 124, fill=BG2)
    d.place("tic_okay.svg", p2_cx - 24, done_y + 10, 48, 44)
    d.label_box(p2_x + 34, done_y + 60, p2_w - 68, 52, "Mark Images Complete\n(Saved Live per Rater)")

    # --- Panel 3: Export & Next Steps (Navy frame) ---
    p3_x, p3_w = 820, 340
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, done_y + 62), (p3_x - 18, done_y + 62), (p3_x - 18, py + 76), (p3_x - 3, py + 76))

    # Completed Dataset
    d.place("database.svg", p3_cx - 32, py + 24, 64, 70)
    d.label_box(p3_x + 36, py + 104, p3_w - 72, 50, "Completed Multi-Rater\nDataset")

    d.arrow((p3_cx, py + 154), (p3_cx, py + 186))

    # Lossless Export
    d.box(p3_x + 18, py + 192, p3_w - 36, 152, fill=BG3)
    d.place("terminal.svg", p3_x + 62, py + 206, 82, 54)
    d.place("json_coco.svg", p3_x + 186, py + 206, 92, 54)
    d.label_box(p3_x + 30, py + 274, p3_w - 60, 56, "Lossless Export & Backup\n(COCO + Project Metadata)")

    # Optional arrow to Diagnostics
    d.arrow((p3_cx, py + 344), (p3_cx, py + 378), dashed=True)

    d.box(p3_x + 18, py + 384, p3_w - 36, 132, fill=BG2)
    d.place("monitor+img.svg", p3_cx - 42, py + 394, 84, 52)
    d.label_box(p3_x + 30, py + 454, p3_w - 60, 50, "Optional: Run Agreement\nDiagnostics in FiftyOne")

    # 3. Bottom Legend Strip
    d.draw_auto_legend(
        756,
        overrides={
            "tic_okay.svg": "Mark Done",
        },
    )

    return d.save(OUTPUT_DIR / "02_simple_creation.svg")


def build_03_quality_screening() -> Path:
    """Additive Guide (c): Quality Screening before labeling."""
    d = WorkflowDiagram(1180, 740)

    # Top Phase Strip: shows where Quality Screening plugs in before Human Labeling
    col_w, gap = 250, 46.6
    xs = [20 + i * (col_w + gap) for i in range(4)]
    ph_y, ph_h, sub_h = 20, 56, 36
    phases = [
        ("1. Project Setup", "Add Screening Questions", None, SECONDARY_C),
        ("2. Quality Screening", "Screen Images in Web UI", "Multiple Independent Screeners", SECONDARY_C),
        ("3. Check & Triage", "Inspect Disagreements", "Filter Good Images Only", SECONDARY),
        ("4. Human Labeling", "Annotate Selected Images", None, PRIMARY),
    ]
    for x, (title, sub1, sub2, border) in zip(xs, phases):
        d.phase_header(x, ph_y, col_w, ph_h, title)
        d.label_box(x, ph_y + 70, col_w, sub_h, sub1, border=border if title != "4. Human Labeling" else None)
        if sub2:
            d.label_box(x, ph_y + 118, col_w, sub_h, sub2, border=border)
    mid_ph = ph_y + ph_h / 2
    for i in range(3):
        d.arrow((xs[i] + col_w + 4, mid_ph), (xs[i + 1] - 4, mid_ph))

    # Expanded Panels (y = 196 .. 636, h = 440)
    py, ph = 196, 440

    # Panel 1: Define & Screen (Orange frame)
    p1_x, p1_w = 20, 360
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)
    d.box(p1_x + 18, py + 18, p1_w - 36, 134, fill=BG3)
    d.place("gear.svg", p1_x + 76, py + 30, 58, 54)
    d.place("web_ui.svg", p1_x + 196, py + 30, 82, 54)
    d.label_box(p1_x + 30, py + 94, p1_w - 60, 46, "Define Questions (Yes/No,\nChoice, Multi-Choice, Number)")

    d.arrow((p1_cx, py + 152), (p1_cx, py + 184))

    d.box(p1_x + 18, py + 190, p1_w - 36, 230, fill=BG2)
    d.place("rater+tag.svg", p1_x + 54, py + 206, 86, 76)
    d.place("rater+tag.svg", p1_x + 216, py + 206, 86, 76)
    d.label_box(p1_x + 30, py + 294, p1_w - 60, 52, "Screeners Rate Each Image\nIndependently (Zoom & Pan)")
    d.label_box(p1_x + 30, py + 356, p1_w - 60, 50, "Answers Stored per Screener\n(Never Overwritten)", bg=BG0, border=BG1, border_width=1.5)

    # Panel 2: Inspect Agreement in FiftyOne (Light Blue frame)
    p2_x, p2_w = 415, 370
    p2_cx = p2_x + p2_w / 2
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 305), (p2_x - 3, py + 305))

    d.box(p2_x + 18, py + 18, p2_w - 36, 148, fill=BG2)
    d.place("admin.svg", p2_x + 68, py + 28, 54, 64)
    d.place("monitor+img.svg", p2_x + 186, py + 32, 82, 58)
    d.label_box(p2_x + 30, py + 102, p2_w - 60, 50, "Quality Screening Diagnostics\nPanel in FiftyOne")

    d.arrow((p2_cx, py + 166), (p2_cx, py + 198))

    d.box(p2_x + 18, py + 204, p2_w - 36, 216, fill=BG3)
    d.place("image+magnifier.svg", p2_x + 62, py + 220, 66, 58)
    d.place("table.svg", p2_x + 226, py + 220, 66, 58)
    d.label_box(p2_x + 30, py + 292, p2_w - 60, 52, "Check Agreement, Overlap &\nCoverage (0 / 1 / 2 / 3+)")
    d.label_box(p2_x + 30, py + 354, p2_w - 60, 52, "Click Any Bar or Cell to\nInspect Issues · Export CSV", bg=BG0, border=BG1, border_width=1.5)

    # Panel 3: Feed into Labeling (Navy frame)
    p3_x, p3_w = 820, 340
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + 305), (p3_x - 3, py + 305))

    d.box(p3_x + 18, py + 18, p3_w - 36, 178, fill=BG2)
    d.place("tic_okay.svg", p3_x + 86, py + 32, 48, 44)
    d.place("cross_no.svg", p3_x + 204, py + 32, 48, 44)
    d.label_box(p3_x + 30, py + 88, p3_w - 60, 44, "Filter by Consensus")
    d.label_box(p3_x + 30, py + 140, p3_w - 60, 44, "Keep Usable · Skip Blurry", bg=BG0, border=BG1, border_width=1.5)

    d.arrow((p3_cx, py + 196), (p3_cx, py + 234))

    d.box(p3_x + 18, py + 240, p3_w - 36, 180, fill=BG3)
    d.place("rater+pen.svg", p3_cx - 42, py + 258, 84, 72)
    d.label_box(p3_x + 30, py + 344, p3_w - 60, 60, "Assign Only Selected Images\nto Labeling Jobs")

    d.draw_auto_legend(
        656,
        overrides={
            "gear.svg": "Questions",
            "admin.svg": "Researcher",
            "tic_okay.svg": "Keep",
            "cross_no.svg": "Skip",
        },
    )
    return d.save(OUTPUT_DIR / "03_quality_screening.svg")


def build_04_super_annotator() -> Path:
    """Additive Guide (d): Super-Annotator Review Loop (CISOL-inspired review cycle)."""
    d = WorkflowDiagram(1180, 740)

    # Top Phase Strip
    col_w, gap = 340, 60
    xs = [20 + i * (col_w + gap) for i in range(3)]
    ph_y, ph_h, sub_h = 20, 56, 36
    d.phase_header(xs[0], ph_y, col_w, ph_h, "1. Assign Reviewers")
    d.label_box(xs[0], ph_y + 70, col_w, sub_h, "Works for Screening, Boxes & Polygons", border=SECONDARY_C)
    d.label_box(xs[0], ph_y + 118, col_w, sub_h, "Full Coverage (No Self-Review)", border=SECONDARY_C)

    d.phase_header(xs[1], ph_y, col_w, ph_h, "2. Review & Feedback Loop")
    d.label_box(xs[1], ph_y + 70, col_w, sub_h, "Inspect Read-Only Labels & Tags", border=SECONDARY)
    d.label_box(xs[1], ph_y + 118, col_w, sub_h, "Approve or Reject with Notes", border=SECONDARY)

    d.phase_header(xs[2], ph_y, col_w, ph_h, "3. Accepted Results")
    d.label_box(xs[2], ph_y + 70, col_w, sub_h, "Revisions Tracked Live", border=PRIMARY)
    d.label_box(xs[2], ph_y + 118, col_w, sub_h, "Ready for Export / Diagnostics", border=PRIMARY)

    mid_ph = ph_y + ph_h / 2
    d.arrow((xs[0] + col_w + 4, mid_ph), (xs[1] - 4, mid_ph))
    d.arrow((xs[1] + col_w + 4, mid_ph), (xs[2] - 4, mid_ph))

    # Expanded Panels (y = 196 .. 636, h = 440)
    py, ph = 196, 440

    # Left Panel: Setup (Orange frame)
    p1_x, p1_w = 20, 290
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)
    d.box(p1_x + 18, py + 18, p1_w - 36, 178, fill=BG3)
    d.place("admin.svg", p1_x + 56, py + 32, 54, 64)
    d.place("web_ui.svg", p1_x + 148, py + 36, 84, 56)
    d.label_box(p1_x + 30, py + 106, p1_w - 60, 74, "Admin Assigns Raters\n& Reviewers on a Job")

    d.arrow((p1_cx, py + 196), (p1_cx, py + 232))

    d.box(p1_x + 18, py + 238, p1_w - 36, 182, fill=BG2)
    d.place("tic_okay.svg", p1_cx - 24, py + 252, 48, 44)
    d.label_box(p1_x + 30, py + 306, p1_w - 60, 98, "Full Coverage Guard\nEvery Rater Must Have\nAnother Reviewer\n(No Self-Review)")

    # Right Wide Panel: The Review Loop (Light Blue frame, CISOL campaign style)
    p2_x, p2_w = 345, 815
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 108), (p2_x - 3, py + 108))

    # Top-Left: Annotator / Screener completes work (both tagging & annotation)
    a_x, a_y, a_w, a_h = p2_x + 27, py + 24, 280, 152
    d.box(a_x, a_y, a_w, a_h, fill=BG3)
    d.place("rater+tag.svg", a_x + 42, a_y + 14, 78, 66)
    d.place("rater+pen.svg", a_x + 160, a_y + 16, 78, 62)
    d.label_box(a_x + 18, a_y + 90, a_w - 36, 48, "Rater Screens or Labels\n& Marks Image Complete")

    # Top-Right: Super-Annotator Inspection
    r_x, r_y, r_w, r_h = p2_x + 513, py + 24, 274, 152
    d.box(r_x, r_y, r_w, r_h, fill=BG2)
    d.place("reviewer.svg", r_x + 42, r_y + 14, 60, 68)
    d.place("image+magnifier.svg", r_x + 154, r_y + 20, 74, 62)
    d.label_box(r_x + 18, r_y + 90, r_w - 36, 48, "Super-Annotator Review\n(Read-Only Inspection)")

    # Bottom-Left: Feedback & Revision Loop (Reject path)
    f_x, f_y, f_w, f_h = p2_x + 27, py + 266, 310, 152
    d.box(f_x, f_y, f_w, f_h, fill=BG3)
    d.place("reviewer.svg", f_x + 36, f_y + 18, 56, 62)
    d.place("speech.svg", f_x + 128, f_y + 22, 52, 46)
    d.place("rater.svg", f_x + 216, f_y + 18, 56, 62)
    d.label_box(f_x + 18, f_y + 90, f_w - 36, 48, "Feedback & Revision\n(Image & Instance Notes)")

    # Bottom-Right: Approved Result (Accept path)
    ok_x, ok_y, ok_w, ok_h = p2_x + 513, py + 266, 274, 152
    d.box(ok_x, ok_y, ok_w, ok_h, fill=BG2)
    d.place("tic_okay.svg", ok_x + 48, ok_y + 24, 52, 48)
    d.place("database.svg", ok_x + 162, ok_y + 18, 56, 62)
    d.label_box(ok_x + 18, ok_y + 90, ok_w - 36, 48, "Approved Result\n(Saved in Dataset)")

    # Center iteration cycle icon (clear of all boxes & arrows)
    d.place("circle.svg", 720, 383, 68, 68)

    # Arrow: Rater -> Reviewer (top)
    d.arrow((a_x + a_w, a_y + a_h / 2), (r_x - 4, r_y + r_h / 2))

    # Approve arrow: Reviewer straight down to Approved, with tic_okay badge cleanly beside it
    r_cx = r_x + r_w / 2
    d.arrow((r_cx, r_y + r_h), (r_cx, ok_y - 4))
    d.place("tic_okay.svg", r_cx + 18, py + 201, 38, 36)

    # Reject arrow: exits left side of Reviewer, drops cleanly between center circle & Approved box, enters Feedback
    d.arrow((r_x, r_y + 122), (824, r_y + 122), (824, f_y + f_h / 2), (f_x + f_w + 4, f_y + f_h / 2))
    d.place("cross_no.svg", 736, f_y + 24, 38, 38)

    # Return arrow: Feedback straight up back to Rater
    d.arrow((a_x + a_w / 2, f_y), (a_x + a_w / 2, a_y + a_h + 4))

    d.draw_auto_legend(
        656,
        overrides={
            "tic_okay.svg": "Approve",
            "cross_no.svg": "Reject",
            "circle.svg": "Review Loop",
        },
    )
    return d.save(OUTPUT_DIR / "04_super_annotator.svg")


def build_05_filtering_and_jobs() -> Path:
    """Additive Guide (e): Fine-Grained Filtering & Job Management."""
    d = WorkflowDiagram(1180, 740)

    col_w, gap = 340, 60
    xs = [20 + i * (col_w + gap) for i in range(3)]
    ph_y, ph_h, sub_h = 20, 56, 36
    d.phase_header(xs[0], ph_y, col_w, ph_h, "1. Select Image Subset")
    d.label_box(xs[0], ph_y + 70, col_w, sub_h, "Folder Tree + Live Preview", border=SECONDARY_C)
    d.label_box(xs[0], ph_y + 118, col_w, sub_h, "Coverage, Tags & Consensus", border=SECONDARY_C)

    d.phase_header(xs[1], ph_y, col_w, ph_h, "2. Safe Job Creation")
    d.label_box(xs[1], ph_y + 70, col_w, sub_h, "Duplicate Assignment Guard", border=SECONDARY)
    d.label_box(xs[1], ph_y + 118, col_w, sub_h, "One Task per Job", border=SECONDARY)

    d.phase_header(xs[2], ph_y, col_w, ph_h, "3. Manage Active Jobs")
    d.label_box(xs[2], ph_y + 70, col_w, sub_h, "Edit Job (Completed Locked)", border=PRIMARY)
    d.label_box(xs[2], ph_y + 118, col_w, sub_h, "Safe Job-Scoped Deletion", border=PRIMARY)

    mid_ph = ph_y + ph_h / 2
    d.arrow((xs[0] + col_w + 4, mid_ph), (xs[1] - 4, mid_ph))
    d.arrow((xs[1] + col_w + 4, mid_ph), (xs[2] - 4, mid_ph))

    py, ph = 196, 440

    # Panel 1: Multi-criteria selection (Orange frame)
    p1_x, p1_w = 20, 420
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)
    d.box(p1_x + 18, py + 18, p1_w - 36, 98, fill=BG2)
    d.place("admin.svg", p1_x + 56, py + 28, 48, 56)
    d.place("web_ui.svg", p1_x + 126, py + 32, 68, 48)
    d.label_box(p1_x + 214, py + 32, 174, 52, "Admin UI\nCreate / Edit Job")

    # 3 filter inputs stacked cleanly
    filters = [
        ("database.svg", "Folder & Image Tree\n(Select / Deselect Any Folder)"),
        ("meta_tag.svg", "FiftyOne Sample Tags\n(Curated Visually in FiftyOne)"),
        ("rater+tag.svg", "Coverage & Screening Consensus\n(Majority / Minority / Full)"),
    ]
    for i, (icon, txt) in enumerate(filters):
        fy = py + 132 + i * 98
        d.box(p1_x + 18, fy, p1_w - 36, 84, fill=BG3 if i % 2 == 0 else BG2)
        d.place(icon, p1_x + 34, fy + 16, 56, 52)
        d.label_box(p1_x + 104, fy + 16, p1_w - 134, 52, txt)

    # Panel 2: Duplicate Guard & Assignment (Light Blue frame)
    p2_x, p2_w = 475, 325
    p2_cx = p2_x + p2_w / 2
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 220), (p2_x - 3, py + 220))

    d.box(p2_x + 18, py + 18, p2_w - 36, 174, fill=BG2)
    d.place("image+magnifier.svg", p2_cx - 32, py + 30, 64, 54)
    d.label_box(p2_x + 30, py + 94, p2_w - 60, 82, "Live Count & Optional\nThumbnail Preview\n(Fast at 10k+ Images)")

    d.arrow((p2_cx, py + 192), (p2_cx, py + 224))

    d.box(p2_x + 18, py + 230, p2_w - 36, 190, fill=BG3)
    d.place("tic_okay.svg", p2_x + 76, py + 244, 46, 42)
    d.place("cross_no.svg", p2_x + 200, py + 244, 46, 42)
    d.label_box(p2_x + 30, py + 298, p2_w - 60, 108, "Duplicate Guard\nBlocks Same Rater +\nSame Task + Same Session\non Overlapping Images")

    # Panel 3: Edit & Delete Lifecycle (Navy frame)
    p3_x, p3_w = 835, 325
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + 320), (p3_x - 3, py + 320))

    d.box(p3_x + 18, py + 18, p3_w - 36, 190, fill=BG2)
    d.place("admin+pen.svg", p3_cx - 36, py + 30, 72, 60)
    d.label_box(p3_x + 30, py + 100, p3_w - 60, 94, "Edit Running Job\nAdd New Images or Raters;\nAlready-Annotated Work\nStays Locked")

    d.box(p3_x + 18, py + 230, p3_w - 36, 190, fill=BG3)
    d.place("cross_no.svg", p3_cx - 24, py + 244, 48, 44)
    d.label_box(p3_x + 30, py + 298, p3_w - 60, 108, "Delete Job Safely\nRemoves Only This Job's\nLabels & Reviews;\nOther Jobs Untouched")

    d.draw_auto_legend(
        656,
        overrides={
            "meta_tag.svg": "FiftyOne Tags",
            "tic_okay.svg": "Allow",
            "cross_no.svg": "Block / Delete",
        },
    )
    return d.save(OUTPUT_DIR / "05_filtering_and_jobs.svg")


def build_06_auto_labeling() -> Path:
    """Additive Guide (f): Native FiftyOne Model-Assisted Auto-Labeling."""
    d = WorkflowDiagram(1180, 740)

    col_w, gap = 250, 46.6
    xs = [20 + i * (col_w + gap) for i in range(4)]
    ph_y, ph_h, sub_h = 20, 56, 36
    phases = [
        ("1. Run Model", "Native FiftyOne Inference", "Any Detector or Segmenter", SECONDARY_C),
        ("2. Register Field", "Stamp Model Provenance", "Available to UI & KαLOS", SECONDARY_C),
        ("3. Enable & Review", "Admin Picks Job Models", "Accept / Edit / Reject", SECONDARY),
        ("4. Compare", "Human vs. Model IAA", "Verified-Only Export", PRIMARY),
    ]
    for x, (title, sub1, sub2, border) in zip(xs, phases):
        d.phase_header(x, ph_y, col_w, ph_h, title)
        d.label_box(x, ph_y + 70, col_w, sub_h, sub1, border=border)
        d.label_box(x, ph_y + 118, col_w, sub_h, sub2, border=border)
    mid_ph = ph_y + ph_h / 2
    for i in range(3):
        d.arrow((xs[i] + col_w + 4, mid_ph), (xs[i + 1] - 4, mid_ph))

    py, ph = 196, 440

    # Panel 1: FiftyOne Native Inference + Register (Orange frame)
    p1_x, p1_w = 20, 340
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)

    d.box(p1_x + 18, py + 18, p1_w - 36, 174, fill=BG3)
    d.place("gear.svg", p1_x + 70, py + 32, 58, 54)
    d.place("monitor+img.svg", p1_x + 190, py + 30, 84, 58)
    d.label_box(p1_x + 30, py + 100, p1_w - 60, 76, "Run Any Model Natively\nin FiftyOne\n(e.g. YOLO, RT-DETR, SAM)")

    d.arrow((p1_cx, py + 192), (p1_cx, py + 226))

    d.box(p1_x + 18, py + 232, p1_w - 36, 188, fill=BG2)
    d.place("meta_tag.svg", p1_x + 76, py + 246, 56, 62)
    d.place("database.svg", p1_x + 202, py + 246, 56, 62)
    d.label_box(p1_x + 30, py + 320, p1_w - 60, 86, "Register Entity Field\nStamps Model Provenance\nin FiftyOne Dataset")

    # Panel 2: Admin Enable + On-Demand Rater Review (Light Blue frame)
    p2_x, p2_w = 395, 420
    p2_cx = p2_x + p2_w / 2
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 326), (p2_x - 16, py + 326), (p2_x - 16, py + 95), (p2_x - 3, py + 95))

    d.box(p2_x + 18, py + 18, p2_w - 36, 148, fill=BG2)
    d.place("admin.svg", p2_x + 84, py + 28, 54, 64)
    d.place("web_ui.svg", p2_x + 224, py + 32, 84, 58)
    d.label_box(p2_x + 30, py + 102, p2_w - 60, 52, "Admin Enables Approved Model(s)\nfor a Labeling Job")

    d.arrow((p2_cx, py + 166), (p2_cx, py + 198))

    d.box(p2_x + 18, py + 204, p2_w - 36, 216, fill=BG3)
    d.place("rater+pen.svg", p2_x + 56, py + 218, 76, 64)
    d.place("tic_okay.svg", p2_x + 186, py + 228, 46, 44)
    d.place("cross_no.svg", p2_x + 282, py + 228, 46, 44)
    d.label_box(p2_x + 30, py + 294, p2_w - 60, 52, "Rater Loads Suggestions on Demand\n(or Labels from Scratch)")
    d.label_box(p2_x + 30, py + 356, p2_w - 60, 52, "Accept · Edit · Reject\nProvenance Tracked per Label", bg=BG0, border=BG1, border_width=1.5)

    # Panel 3: Compare & Export (Navy frame)
    p3_x, p3_w = 850, 310
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + 310), (p3_x - 3, py + 310))

    d.box(p3_x + 18, py + 18, p3_w - 36, 186, fill=BG2)
    d.place("kalos_heatmap_clean.svg", p3_cx - 56, py + 26, 112, 96)
    d.label_box(p3_x + 30, py + 130, p3_w - 60, 62, "Compare Humans vs.\nModels in Diagnostics")

    d.arrow((p3_cx, py + 204), (p3_cx, py + 236))

    d.box(p3_x + 18, py + 242, p3_w - 36, 178, fill=BG3)
    d.place("json_coco.svg", p3_cx - 46, py + 258, 92, 52)
    d.label_box(p3_x + 30, py + 322, p3_w - 60, 84, "Export All Labels or\nHuman-Verified Only\n(Excludes Unreviewed)")

    d.draw_auto_legend(
        656,
        overrides={
            "gear.svg": "Model",
            "meta_tag.svg": "Register Field",
            "tic_okay.svg": "Accept",
            "cross_no.svg": "Reject",
        },
    )
    return d.save(OUTPUT_DIR / "06_auto_labeling.svg")


def build_07_sessions() -> Path:
    """Additive Guide (g): Multi-Session Studies (Intra- & Inter-Annotator Consistency)."""
    d = WorkflowDiagram(1180, 740)

    col_w, gap = 340, 60
    xs = [20 + i * (col_w + gap) for i in range(3)]
    ph_y, ph_h, sub_h = 20, 56, 36
    d.phase_header(xs[0], ph_y, col_w, ph_h, "1. Define Sessions")
    d.label_box(xs[0], ph_y + 70, col_w, sub_h, "Create Named Rounds", border=SECONDARY_C)
    d.label_box(xs[0], ph_y + 118, col_w, sub_h, "Select Session per Job", border=SECONDARY_C)

    d.phase_header(xs[1], ph_y, col_w, ph_h, "2. Repeated Labeling")
    d.label_box(xs[1], ph_y + 70, col_w, sub_h, "Same Raters, New Round", border=SECONDARY)
    d.label_box(xs[1], ph_y + 118, col_w, sub_h, "Stored Separately per Session", border=SECONDARY)

    d.phase_header(xs[2], ph_y, col_w, ph_h, "3. Consistency Analysis")
    d.label_box(xs[2], ph_y + 70, col_w, sub_h, "Per-Session Agreement", border=PRIMARY)
    d.label_box(xs[2], ph_y + 118, col_w, sub_h, "Rater Self-Consistency", border=PRIMARY)

    mid_ph = ph_y + ph_h / 2
    d.arrow((xs[0] + col_w + 4, mid_ph), (xs[1] - 4, mid_ph))
    d.arrow((xs[1] + col_w + 4, mid_ph), (xs[2] - 4, mid_ph))

    py, ph = 196, 440

    # Panel 1: Sessions Tab (Orange frame)
    p1_x, p1_w = 20, 300
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)
    d.box(p1_x + 16, py + 18, p1_w - 32, 174, fill=BG3)
    d.place("admin.svg", p1_x + 54, py + 30, 54, 64)
    d.place("web_ui.svg", p1_x + 162, py + 34, 84, 58)
    d.label_box(p1_x + 24, py + 104, p1_w - 48, 72, "Admin UI: Sessions Tab\nCreate Rounds with\nID & Description")

    d.arrow((p1_cx, py + 192), (p1_cx, py + 226))

    d.box(p1_x + 16, py + 232, p1_w - 32, 188, fill=BG2)
    d.label_box(p1_x + 28, py + 252, p1_w - 56, 42, "Session 1 — Initial Round", bg=BG0, border=SECONDARY_C, border_width=2.0)
    d.label_box(p1_x + 28, py + 308, p1_w - 56, 42, "Session 2 — Repeat Round", bg=BG0, border=SECONDARY, border_width=2.0)
    d.label_box(p1_x + 28, py + 364, p1_w - 56, 42, "Chosen in Job Dropdown")

    # Panel 2: Multi-Round Labeling (Light Blue frame)
    p2_x, p2_w = 355, 435
    p2_cx = p2_x + p2_w / 2
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)
    d.arrow((p1_x + p1_w + 4, py + 320), (p2_x - 3, py + 320))

    # Session 1 box & Session 2 box with generous breathing room around cycle icon
    s_w = 166
    s1_x, s2_x = p2_x + 16, p2_x + p2_w - 16 - s_w
    d.box(s1_x, py + 18, s_w, 200, fill=BG3)
    d.place("rater+pen.svg", s1_x + (s_w - 74) / 2, py + 34, 74, 66)
    d.label_box(s1_x + 10, py + 114, s_w - 20, 88, "Round 1 (S1)\nRaters Label\nImage Set")

    d.box(s2_x, py + 18, s_w, 200, fill=BG2)
    d.place("rater+pen.svg", s2_x + (s_w - 74) / 2, py + 34, 74, 66)
    d.label_box(s2_x + 10, py + 114, s_w - 20, 88, "Round 2 (S2)\nSame Raters\nRe-Label Later")

    d.place("circle.svg", p2_cx - 21, py + 97, 42, 42)

    # Both save separately into Dataset
    d.arrow((s1_x + s_w / 2, py + 218), (s1_x + s_w / 2, py + 244), (p2_cx, py + 244), (p2_cx, py + 266))
    d.arrow((s2_x + s_w / 2, py + 218), (s2_x + s_w / 2, py + 244), (p2_cx, py + 244), (p2_cx, py + 266))

    d.box(p2_x + 16, py + 270, p2_w - 32, 150, fill=BG2)
    d.place("database.svg", p2_cx - 28, py + 280, 56, 62)
    d.label_box(p2_x + 28, py + 350, p2_w - 56, 56, "Stored per (Rater, Session)\nZero Overwrites Across Rounds")

    # Panel 3: 3-Tier KαLOS Session Analysis (Navy frame)
    p3_x, p3_w = 825, 335
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + 345), (p3_x - 3, py + 345))

    d.box(p3_x + 16, py + 18, p3_w - 32, 210, fill=BG2)
    d.place("kalos_self_consistency_clean.svg", p3_x + 28, py + 28, p3_w - 56, 126)
    d.label_box(p3_x + 24, py + 162, p3_w - 48, 52, "Multi-Session Consistency\nin FiftyOne Diagnostics")

    d.arrow((p3_cx, py + 228), (p3_cx, py + 258))

    d.box(p3_x + 16, py + 264, p3_w - 32, 156, fill=BG3)
    d.label_box(p3_x + 24, py + 278, p3_w - 48, 40, "Tier 1: Overall Agreement")
    d.label_box(p3_x + 24, py + 324, p3_w - 48, 40, "Tier 2: Per-Session Agreement")
    d.label_box(p3_x + 24, py + 370, p3_w - 48, 40, "Tier 3: Rater Self-Consistency")

    d.draw_auto_legend(
        656,
        overrides={
            "circle.svg": "Repeat Round",
        },
    )
    return d.save(OUTPUT_DIR / "07_sessions.svg")


def build_08_example_project() -> Path:
    """Overarching Example Project: All Features End-to-End Campaign."""
    d = WorkflowDiagram(1180, 820)

    # 1. Top Phase Strip (5 overarching phases)
    col_w, gap = 204, 30
    xs = [20 + i * (col_w + gap) for i in range(5)]
    ph_y, ph_h, sub_h = 20, 56, 36
    phases = [
        ("1. Problem & Draft", "Draft Guidelines", "Project Setup (b)", SECONDARY_C, SECONDARY_C),
        ("2. Guideline Loops", "Pilot Screening (c)", "Pilot Labeling (a, b, g)", SECONDARY_C, SECONDARY),
        ("3. Campaigns", "Full Screening (c, d, e)", "Full Labeling (b, d, e)", SECONDARY_C, SECONDARY),
        ("4. Auto-Labeling", "Enough Data Gathered", "Model-Assisted (d, f)", SECONDARY, SECONDARY),
        ("5. Audit & Release", "Final Diagnostics (a, g)", "Dataset Export (b, f)", PRIMARY, PRIMARY),
    ]
    for x, (title, sub1, sub2, b1, b2) in zip(xs, phases):
        d.phase_header(x, ph_y, col_w, ph_h, title)
        d.label_box(x, ph_y + 70, col_w, sub_h, sub1, border=b1)
        d.label_box(x, ph_y + 118, col_w, sub_h, sub2, border=b2)
    mid_ph = ph_y + ph_h / 2
    for i in range(4):
        d.arrow((xs[i] + col_w + 4, mid_ph), (xs[i + 1] - 4, mid_ph))

    # 2. Expanded Overarching Campaign Map (y = 196 .. 680, h = 484)
    py, ph = 196, 484

    # --- Left Panel: Phase 1 — Problem Definition & Setup (Orange frame) ---
    p1_x, p1_w = 20, 210
    p1_cx = p1_x + p1_w / 2
    d.box(p1_x, py, p1_w, ph, fill=BG0, stroke=SECONDARY_C)

    d.box(p1_x + 14, py + 16, p1_w - 28, 206, fill=BG3)
    d.place("admin.svg", p1_x + 32, py + 28, 52, 60)
    d.place("doc.svg", p1_x + 118, py + 28, 52, 60)
    d.label_box(p1_x + 22, py + 100, p1_w - 44, 108, "Define Task &\nDraft Screening /\nAnnotation\nGuidelines (v1)")

    d.arrow((p1_cx, py + 222), (p1_cx, py + 256))

    d.box(p1_x + 14, py + 262, p1_w - 28, 206, fill=BG2)
    d.place("gear.svg", p1_x + 34, py + 278, 52, 52)
    d.place("database.svg", p1_x + 118, py + 274, 52, 58)
    d.label_box(p1_x + 22, py + 346, p1_w - 44, 108, "Setup project.yaml\n& Ingest Raw\nImages\n(Guide b)")

    # --- Middle Wide Panel: Phases 2, 3 & 4 (Light Blue frame) ---
    p2_x, p2_w = 258, 640
    d.box(p2_x, py, p2_w, ph, fill=BG0, stroke=SECONDARY)

    # Split arrow from Phase 1 into parallel Screening (top) & Annotation (bottom) tracks
    d.arrow((p1_x + p1_w + 4, py + 365), (p2_x - 14, py + 365), (p2_x - 14, py + 120), (p2_x - 3, py + 120))
    d.arrow((p1_x + p1_w + 4, py + 365), (p2_x - 14, py + 365), (p2_x - 14, py + 362), (p2_x - 3, py + 362))

    # Track A (Top): Screening Guideline Loop -> Full Screening Campaign
    t1_y, t_h = py + 16, 206
    b2a_x, b2a_w = p2_x + 18, 210
    d.box(b2a_x, t1_y, b2a_w, t_h, fill=BG3)
    d.place("rater+tag.svg", b2a_x + 16, t1_y + 16, 62, 54)
    d.place("circle.svg", b2a_x + 87, t1_y + 24, 36, 36)
    d.place("doc+search.svg", b2a_x + 132, t1_y + 14, 60, 58)
    d.label_box(b2a_x + 12, t1_y + 84, b2a_w - 24, 108, "Iterative Screening\nGuidelines +\nDiagnostics\n(Guides c, d)")

    b3a_x, b3a_w = p2_x + 258, 178
    d.arrow((b2a_x + b2a_w, t1_y + t_h / 2), (b3a_x - 4, t1_y + t_h / 2))
    d.box(b3a_x, t1_y, b3a_w, t_h, fill=BG2)
    d.place("doc+okay.svg", b3a_x + 22, t1_y + 14, 56, 58)
    d.place("rater+tag.svg", b3a_x + 96, t1_y + 16, 62, 54)
    d.label_box(b3a_x + 12, t1_y + 84, b3a_w - 24, 108, "Full Screening\nCampaign\n(Guides c, d, e)")

    # Track B (Bottom): Annotation Guideline Loop -> Full Annotation Campaign
    t2_y = py + 262
    d.box(b2a_x, t2_y, b2a_w, t_h, fill=BG3)
    d.place("rater+pen.svg", b2a_x + 16, t2_y + 16, 62, 54)
    d.place("circle.svg", b2a_x + 87, t2_y + 24, 36, 36)
    d.place("doc+search.svg", b2a_x + 132, t2_y + 14, 60, 58)
    d.label_box(b2a_x + 12, t2_y + 84, b2a_w - 24, 108, "Iterative Annotation\nGuidelines +\nKαLOS (Guides a, b, g)")

    d.arrow((b2a_x + b2a_w, t2_y + t_h / 2), (b3a_x - 4, t2_y + t_h / 2))
    d.box(b3a_x, t2_y, b3a_w, t_h, fill=BG2)
    d.place("doc+okay.svg", b3a_x + 22, t2_y + 14, 56, 58)
    d.place("rater+pen.svg", b3a_x + 96, t2_y + 16, 62, 54)
    d.label_box(b3a_x + 12, t2_y + 84, b3a_w - 24, 108, "Full Annotation\nCampaign\n(Guides b, d, e)")

    # Screened usable images feed down from Full Screening -> Full Annotation
    d.arrow((b3a_x + b3a_w / 2, t1_y + t_h), (b3a_x + b3a_w / 2, t2_y - 4))

    # Phase 4 Box (Right side of middle panel): Model-Assisted Scaling
    b4_x, b4_w = p2_x + 462, 160
    b4_y, b4_h = py + 74, 336
    d.arrow((b3a_x + b3a_w, t2_y + t_h / 2), (b4_x - 4, t2_y + t_h / 2))
    d.box(b4_x, b4_y, b4_w, b4_h, fill=BG3)
    d.place("gear.svg", b4_x + 20, b4_y + 20, 50, 50)
    d.place("web_ui.svg", b4_x + 82, b4_y + 22, 62, 46)
    d.place("reviewer.svg", b4_x + 54, b4_y + 84, 52, 60)
    d.label_box(
        b4_x + 12,
        b4_y + 158,
        b4_w - 24,
        162,
        "Enough Clean\nData Gathered\n→ Model-Assisted\nAuto-Labeling &\nReview\n(Guides d, e, f)",
    )

    # --- Right Panel: Phase 5 — Final Diagnostics & Release (Navy frame) ---
    p3_x, p3_w = 926, 234
    p3_cx = p3_x + p3_w / 2
    d.box(p3_x, py, p3_w, ph, fill=BG0, stroke=PRIMARY)
    d.arrow((p2_x + p2_w + 4, py + ph / 2), (p3_x - 3, py + ph / 2))

    d.box(p3_x + 14, py + 16, p3_w - 28, 224, fill=BG2)
    d.place("monitor+img.svg", p3_x + 26, py + 28, 70, 50)
    d.place("kalos_agreement_dist_clean.svg", p3_x + 106, py + 24, 102, 62)
    d.label_box(p3_x + 22, py + 100, p3_w - 44, 126, "Final Diagnostics\nHumans, Sessions\n& Models\n(Guides a, c, g)")

    d.arrow((p3_cx, py + 240), (p3_cx, py + 272))

    d.box(p3_x + 14, py + 278, p3_w - 28, 190, fill=BG3)
    d.place("json_coco.svg", p3_x + 26, py + 298, 80, 48)
    d.place("table.svg", p3_x + 132, py + 294, 58, 54)
    d.label_box(p3_x + 22, py + 362, p3_w - 44, 92, "Dataset Release &\nBackup Export\n(Guides b, f)")

    d.draw_auto_legend(
        700,
        overrides={
            "gear.svg": "Config / Model",
            "circle.svg": "Iterative Loop",
            "table.svg": "Reports",
        },
    )
    return d.save(OUTPUT_DIR / "08_example_project.svg")


def main() -> None:
    builders = (
        build_01_diagnostics,
        build_02_simple_creation,
        build_03_quality_screening,
        build_04_super_annotator,
        build_05_filtering_and_jobs,
        build_06_auto_labeling,
        build_07_sessions,
        build_08_example_project,
    )
    for builder in builders:
        out = builder()
        print(f"Generated {out}")


if __name__ == "__main__":
    main()
