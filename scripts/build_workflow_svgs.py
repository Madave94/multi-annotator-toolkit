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


class WorkflowDiagram:
    """Clean grid/layout helper built on `drawsvg` (shapes/text/arrows) + `svgutils` (components)."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.drawing = draw.Drawing(width, height)
        self.drawing.append(draw.Rectangle(0, 0, width, height, fill=BG0))
        self.components: list[sc.Element] = []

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

    def place(self, filename: str, x: float, y: float, max_w: float, max_h: float) -> None:
        """Load an SVG component from `assets/components/`, scale to fit, and center in (x, y, max_w, max_h)."""
        path = COMPONENTS_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Component SVG not found: {path}")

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

    # 3. Bottom Legend Strip (distinct dark-slate Legend title block + evenly centered items)
    leg_x, leg_y, leg_w, leg_h = 20, 784, 1140, 66
    d.box(leg_x, leg_y, leg_w, leg_h, fill=BG0, stroke=SUPPORT, stroke_width=2.5)
    title_w = 104
    d.phase_header(leg_x, leg_y, title_w, leg_h, "Legend")

    legend_items = [
        ("admin.svg", "Researcher", 34, 40),
        ("terminal.svg", "CLI", 40, 32),
        ("monitor+img.svg", "FiftyOne App", 42, 34),
        ("database.svg", "Dataset", 32, 38),
        ("meta_tag.svg", "Register Field", 32, 38),
        ("table.svg", "Report", 36, 34),
    ]
    item_widths = [(iw, ih, max(54, len(lbl) * 9.0 + 18)) for _, lbl, iw, ih in legend_items]
    total_content_w = sum(iw + 6 + lw for iw, _, lw in item_widths)
    avail_w = leg_w - title_w
    gap_x = (avail_w - total_content_w) / (len(legend_items) + 1)

    cursor_x = leg_x + title_w + gap_x
    for (fname, lbl, iw, ih), (_, _, lbl_w) in zip(legend_items, item_widths):
        d.place(fname, cursor_x, leg_y + (leg_h - ih) / 2, iw, ih)
        d.label_box(cursor_x + iw + 6, leg_y + 15, lbl_w, 36, lbl)
        cursor_x += iw + 6 + lbl_w + gap_x

    return d.save(OUTPUT_DIR / "01_diagnostics.svg")


def main() -> None:
    out = build_01_diagnostics()
    print(f"Generated {out}")


if __name__ == "__main__":
    main()
