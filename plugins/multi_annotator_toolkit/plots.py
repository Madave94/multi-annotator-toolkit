"""Pure Plotly figure & markdown table builders for the FiftyOne KαLOS Diagnostics panel.

Kept inside the plugin package so standalone plugin installations remain self-contained.
"""

from __future__ import annotations

from typing import Any

PLOT_CONFIG: dict[str, Any] = {"displayModeBar": False}
BASE_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
}


def build_principled_table_md(cfg: dict[str, Any]) -> str:
    metrics = cfg["metrics"]
    metric_names = sorted(
        metrics.keys(),
        key=lambda k: metrics[k]["ks_statistic"] or -1.0,
        reverse=True,
    )
    rows = [
        "| Metric | KS Statistic | τ* (Distance) | Recommended Similarity (1 − τ*) |",
        "|---|---:|---:|---:|",
    ]
    for name in metric_names:
        info = metrics[name]
        star = " ★" if name == cfg["best_metric"] else ""
        rows.append(
            f"| `{name}`{star} | `{info['ks_statistic']:.4f}` | "
            f"`{info['tau_star_distance']:.3f}` | **`{info['recommended_similarity_threshold']:.3f}`** |"
        )
    return "\n".join(rows)


def build_principled_figure(chosen: str, metric: dict[str, Any]) -> tuple[list[dict], dict]:
    tau_d = metric["tau_star_distance"]
    data = [
        {
            "name": f"Observed D_o (mean={metric['mean_do']:.2f})",
            "type": "bar",
            "x": metric["bin_centers"],
            "y": metric["do_hist"],
            "opacity": 0.65,
            "marker": {"color": "#3B82F6"},
        },
        {
            "name": f"Expected D_e (mean={metric['mean_de']:.2f})",
            "type": "bar",
            "x": metric["bin_centers"],
            "y": metric["de_hist"],
            "opacity": 0.65,
            "marker": {"color": "#F59E0B"},
        },
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": f"Principled Config: {chosen} (KS = {metric['ks_statistic']:.4f})"},
        "xaxis": {"title": "Disagreement Distance (1 − Similarity)", "range": [-0.02, 1.02]},
        "yaxis": {"title": "Relative Frequency"},
        "barmode": "overlay",
        "margin": {"l": 55, "r": 20, "t": 45, "b": 55},
        "legend": {"orientation": "h", "y": -0.22},
        "shapes": [
            {
                "type": "line",
                "x0": tau_d,
                "x1": tau_d,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "#10B981", "width": 3, "dash": "dash"},
            }
        ],
    }
    return data, layout


def build_alpha_hist_figure(
    selected_run: str, sel_vals: list[float], oth_vals: list[float]
) -> tuple[list[dict], dict]:
    data = [
        {
            "name": "Selected",
            "x": sel_vals,
            "type": "histogram",
            "marker": {"color": "#FF6D05"},
            "xbins": {"start": -1.0, "end": 1.0001, "size": 0.1},
        },
        {
            "name": "Outside Range",
            "x": oth_vals,
            "type": "histogram",
            "marker": {"color": "#6B7280"},
            "xbins": {"start": -1.0, "end": 1.0001, "size": 0.1},
        },
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": f"Per-Image KαLOS α — {selected_run}"},
        "xaxis": {"title": "Vision Alpha (α)", "range": [-1.05, 1.05]},
        "yaxis": {"title": "Samples"},
        "barmode": "overlay",
        "margin": {"l": 55, "r": 20, "t": 45, "b": 55},
        "legend": {"orientation": "h", "y": -0.22},
    }
    return data, layout


def build_difficulty_figure(
    mean_d: dict[str, Any], glob_d: dict[str, Any]
) -> tuple[list[dict], dict]:
    diffs = [(cls, val) for cls, val in mean_d.items() if val is not None]
    diffs.sort(key=lambda kv: kv[1])
    top = list(reversed(diffs[:25]))
    data = [
        {
            "name": "Mean Image α",
            "type": "bar",
            "orientation": "h",
            "y": [k for k, _ in top],
            "x": [v for _, v in top],
            "marker": {"color": "#3B82F6"},
        },
        {
            "name": "Global Dataset α",
            "type": "bar",
            "orientation": "h",
            "y": [k for k, _ in top],
            "x": [glob_d.get(k) for k, _ in top],
            "marker": {"color": "#F59E0B"},
        },
    ]
    layout = {
        **BASE_LAYOUT,
        "barmode": "group",
        "height": max(360, 28 * len(top) + 95),
        "title": {"text": "Class Recognition Difficulty (Lowest 25 — Mean vs Global α)"},
        "xaxis": {"title": "Vision Alpha (α)", "range": [-1.05, 1.05]},
        "yaxis": {"automargin": True},
        "margin": {"l": 140, "r": 20, "t": 45, "b": 55},
        "legend": {"orientation": "h", "y": -0.15},
    }
    return data, layout


def build_lsa_figure(
    lsa_m: dict[str, Any], lsa_g: dict[str, Any], base_tau: float
) -> tuple[list[dict], dict]:
    thrs = sorted(lsa_m.keys(), key=float)
    xs = [float(t) for t in thrs]
    ys_m = [lsa_m[t] for t in thrs]
    ys_g = [lsa_g.get(t) for t in thrs]
    data = [
        {
            "name": "Mean Image α",
            "type": "scatter",
            "mode": "lines+markers",
            "x": xs,
            "y": ys_m,
            "line": {"color": "#3B82F6", "width": 3},
        },
        {
            "name": "Global Dataset α",
            "type": "scatter",
            "mode": "lines+markers",
            "x": xs,
            "y": ys_g,
            "line": {"color": "#F59E0B", "width": 3, "dash": "dot"},
        },
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": "Localization Sensitivity Analysis — α(τ)"},
        "xaxis": {"title": "Similarity Threshold (τ)", "range": [0.0, 1.02]},
        "yaxis": {"title": "Vision Alpha (α)", "range": [-1.05, 1.05]},
        "margin": {"l": 55, "r": 20, "t": 45, "b": 55},
        "legend": {"orientation": "h", "y": -0.22},
        "shapes": [
            {
                "type": "line",
                "x0": base_tau,
                "x1": base_tau,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "#10B981", "width": 2, "dash": "dash"},
            }
        ],
    }
    return data, layout


def build_vitality_figure(
    vits: list[tuple[str, float]], counts: dict[str, int]
) -> tuple[list[dict], dict]:
    eids = [k for k, _ in vits]
    ys = [v for _, v in vits]
    cnts = [counts.get(k, 1) for k in eids]
    max_c = max(cnts) if cnts else 1
    sizes = [max(22, int((c / max_c) * 56)) for c in cnts]
    data = [
        {
            "type": "scatter",
            "mode": "markers+text",
            "x": eids,
            "y": ys,
            "text": [str(c) for c in cnts],
            "textposition": "middle center",
            "textfont": {"color": "#ffffff", "size": 12},
            "marker": {
                "size": sizes,
                "color": "#10B981",
                "opacity": 0.85,
                "line": {"width": 2, "color": "#065F46"},
            },
        }
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": "Annotator Vitality (Bubble Size = Image Count)"},
        "xaxis": {"title": "Entity"},
        "yaxis": {"title": "Mean Vitality (Δα)"},
        "margin": {"l": 60, "r": 20, "t": 45, "b": 60},
        "shapes": [
            {
                "type": "line",
                "x0": 0,
                "x1": 1,
                "xref": "paper",
                "y0": 0,
                "y1": 0,
                "line": {"color": "#9CA3AF", "width": 2, "dash": "dash"},
            }
        ],
    }
    return data, layout


def build_collaboration_figure(
    run_info: dict[str, Any], agg_mode: str
) -> tuple[list[dict], dict] | None:
    collab_key = (
        "global_collaboration_matrix"
        if agg_mode == "global"
        else "mean_collaboration_matrix"
    )
    collab = run_info.get(collab_key) or {}
    entities = sorted(
        set(run_info.get("entities", []))
        | set(collab.keys())
        | {e2 for row in collab.values() for e2 in row.keys()}
    )
    z = []
    text = []
    has_any_pair = False
    for e1 in entities:
        row_z = []
        row_t = []
        for e2 in entities:
            if e1 == e2:
                row_z.append(None)
                row_t.append("—")
            else:
                val = collab.get(e1, {}).get(e2)
                if val is None:
                    val = collab.get(e2, {}).get(e1)
                if val is not None:
                    has_any_pair = True
                row_z.append(val)
                row_t.append(f"{val:.3f}" if val is not None else "N/A")
        z.append(row_z)
        text.append(row_t)

    if not has_any_pair:
        return None

    label_txt = "Global α" if agg_mode == "global" else "Mean α"
    data = [
        {
            "type": "heatmap",
            "x": entities,
            "y": entities,
            "z": z,
            "text": text,
            "texttemplate": "%{text}",
            "zmin": -1.0,
            "zmax": 1.0,
            "colorscale": "RdYlGn",
        }
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": f"Pairwise Collaboration Matrix ({label_txt})"},
        "margin": {"l": 80, "r": 40, "t": 45, "b": 70},
    }
    return data, layout


def build_sessions_figure(
    sess: dict[str, Any], intra: dict[str, Any]
) -> tuple[list[dict], dict]:
    traces = []
    if sess:
        s_keys = sorted(sess.keys())
        traces.append(
            {
                "name": "Tier 2: Per-Session Inter-IAA",
                "type": "bar",
                "x": [f"Session {k}" for k in s_keys],
                "y": [sess[k] for k in s_keys],
                "marker": {"color": "#3B82F6"},
            }
        )
    if intra:
        i_keys = sorted(intra.keys())
        traces.append(
            {
                "name": "Tier 3: Entity Intra-IAA (Self-Consistency)",
                "type": "bar",
                "x": i_keys,
                "y": [intra[k] for k in i_keys],
                "marker": {"color": "#10B981"},
            }
        )
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": "3-Tier Session Inter-IAA & Entity Self-Consistency"},
        "yaxis": {"title": "Mean α", "range": [-1.05, 1.05]},
        "margin": {"l": 55, "r": 20, "t": 45, "b": 60},
        "legend": {"orientation": "h", "y": -0.22},
    }
    return traces, layout


def build_screening_attributes_figure(
    attributes: dict[str, dict[str, Any]],
) -> tuple[list[dict], dict] | None:
    keys = list(attributes.keys())
    if not keys:
        return None
    alphas = [attributes[k].get("krippendorff_alpha") for k in keys]
    exacts = [attributes[k].get("exact_agreement") for k in keys]
    dis_txt = [
        f"{attributes[k].get('disagreed_images', 0)} disagreed"
        for k in keys
    ]
    data = [
        {
            "name": "Krippendorff α",
            "type": "bar",
            "x": keys,
            "y": alphas,
            "text": [f"{a:.2f}" if a is not None else "—" for a in alphas],
            "textposition": "outside",
            "marker": {"color": "#3B82F6"},
        },
        {
            "name": "Exact Agreement",
            "type": "bar",
            "x": keys,
            "y": exacts,
            "text": dis_txt,
            "textposition": "outside",
            "marker": {"color": "#10B981"},
        },
    ]
    layout = {
        **BASE_LAYOUT,
        "barmode": "group",
        "height": 380,
        "title": {"text": "Quality Screening — Per-Attribute Agreement (Click Bar to Filter Disagreed)"},
        "xaxis": {"title": "Screening Attribute"},
        "yaxis": {"title": "Score", "range": [-1.05, 1.18]},
        "margin": {"l": 55, "r": 20, "t": 45, "b": 60},
        "legend": {"orientation": "h", "y": -0.22},
    }
    return data, layout


def build_screening_overlap_figure(
    report: dict[str, Any], attr_scope: str = "__all__"
) -> tuple[list[dict], dict] | None:
    matrix = (report.get("pairwise_overlap") or {}).get(attr_scope) or {}
    entities = sorted(report.get("entities", {}).keys())
    if not entities:
        return None
    z: list[list[float | None]] = []
    text: list[list[str]] = []
    for e1 in entities:
        row_z: list[float | None] = []
        row_t: list[str] = []
        for e2 in entities:
            if e1 == e2:
                cnt = report["entities"][e1]["screened_images"]
                row_z.append(None)
                row_t.append(f"n={cnt}")
            else:
                cell = matrix.get(e1, {}).get(e2)
                if not cell or cell["shared_images"] == 0:
                    row_z.append(None)
                    row_t.append("0 shared")
                else:
                    ag = cell["exact_agreement"]
                    n_sh = cell["shared_images"]
                    n_dis = cell["disagreed_images"]
                    row_z.append(ag)
                    pct = f"{ag * 100:.0f}%" if ag is not None else "—"
                    row_t.append(f"{pct}<br>({n_dis} diff / {n_sh})")
        z.append(row_z)
        text.append(row_t)

    scope_lbl = "All Attributes" if attr_scope == "__all__" else f"Attribute: {attr_scope}"
    data = [
        {
            "type": "heatmap",
            "x": entities,
            "y": entities,
            "z": z,
            "text": text,
            "texttemplate": "%{text}",
            "zmin": 0.0,
            "zmax": 1.0,
            "colorscale": "RdYlGn",
        }
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": f"Screener Overlap & Agreement ({scope_lbl})"},
        "margin": {"l": 85, "r": 40, "t": 45, "b": 70},
    }
    return data, layout


def build_screening_coverage_figure(
    coverage_sample_ids: dict[str, list[str]],
) -> tuple[list[dict], dict] | None:
    if not coverage_sample_ids:
        return None
    keys = sorted(coverage_sample_ids.keys(), key=int)
    labels = []
    counts = []
    colors = []
    for k in keys:
        n = int(k)
        if n == 0:
            labels.append("0 (Unscreened)")
            colors.append("#9CA3AF")
        elif n == 1:
            labels.append("1 (Singleton)")
            colors.append("#F59E0B")
        else:
            labels.append(f"{n} Screeners")
            colors.append("#3B82F6" if n == 2 else "#10B981")
        counts.append(len(coverage_sample_ids[k]))

    data = [
        {
            "type": "bar",
            "x": labels,
            "y": counts,
            "text": [str(c) for c in counts],
            "textposition": "outside",
            "marker": {"color": colors},
        }
    ]
    layout = {
        **BASE_LAYOUT,
        "height": 380,
        "title": {"text": "Quality Screening Coverage (Click Bar to Filter Grid)"},
        "xaxis": {"title": "Screeners per Image"},
        "yaxis": {"title": "Images"},
        "margin": {"l": 55, "r": 20, "t": 45, "b": 60},
    }
    return data, layout
