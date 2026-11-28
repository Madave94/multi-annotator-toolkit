"""Quality Screening agreement diagnostics (Krippendorff's α, consensus) and CSV/JSON export."""

from __future__ import annotations

from collections import Counter
import csv
import json
import os
from pathlib import Path
from statistics import median
from typing import Any

import fiftyone as fo

from multi_annotator_toolkit.jobs import get_screening_schema
from multi_annotator_toolkit.schema import SCREENING_FIELD, ensure_dataset_schema


def _normalize_val(val: Any, field_type: str) -> Any:
    if field_type == "bool":
        return bool(val)
    if field_type == "multi_choice":
        return tuple(sorted(str(v) for v in (val or [])))
    if field_type == "number":
        return float(val)
    return str(val)


def _pair_distance(a: Any, b: Any, field_type: str) -> float:
    if field_type == "number":
        d = float(a) - float(b)
        return d * d
    if field_type == "multi_choice":
        sa, sb = set(a), set(b)
        union = sa | sb
        if not union:
            return 0.0
        return 1.0 - (len(sa & sb) / len(union))
    return 0.0 if a == b else 1.0


def _krippendorff_alpha(units: list[list[Any]], field_type: str) -> float | None:
    """Compute Krippendorff's α over multi-rated units (`len(unit) >= 2`)."""
    valid = [u for u in units if len(u) >= 2]
    if not valid:
        return None

    # Observed disagreement D_o
    do_num = 0.0
    total_values: list[Any] = []
    for u in valid:
        m = len(u)
        total_values.extend(u)
        pair_sum = 0.0
        for i in range(m):
            for j in range(i + 1, m):
                pair_sum += _pair_distance(u[i], u[j], field_type)
        do_num += (2.0 * pair_sum) / (m - 1)

    n = len(total_values)
    if n < 2:
        return None
    d_o = do_num / n

    # Expected disagreement D_e over all unordered pairs across the pooled values
    de_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            de_sum += _pair_distance(total_values[i], total_values[j], field_type)
    d_e = (2.0 * de_sum) / (n * (n - 1))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(1.0 - (d_o / d_e), 4)


def _consensus_value(vals: list[Any], field_type: str) -> Any:
    if not vals:
        return None
    if field_type == "number":
        return round(float(median(vals)), 4)
    if field_type == "multi_choice":
        n = len(vals)
        counts: Counter[str] = Counter()
        for tup in vals:
            for item in tup:
                counts[item] += 1
        return sorted(k for k, c in counts.items() if c / n >= 0.5)
    counts = Counter(vals)
    top_val, _ = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]
    return top_val


def _infer_schema(dataset: fo.Dataset) -> list[dict[str, Any]]:
    schema = get_screening_schema(dataset)
    if schema:
        return schema
    inferred: dict[str, str] = {}
    for smap in dataset.values(SCREENING_FIELD):
        if not isinstance(smap, dict):
            continue
        for ent_vals in smap.values():
            if not isinstance(ent_vals, dict):
                continue
            for k, v in ent_vals.items():
                if k in inferred or v is None:
                    continue
                if isinstance(v, bool):
                    inferred[k] = "bool"
                elif isinstance(v, (int, float)):
                    inferred[k] = "number"
                elif isinstance(v, list):
                    inferred[k] = "multi_choice"
                else:
                    inferred[k] = "choice"
    return [{"key": k, "label": k, "type": t} for k, t in sorted(inferred.items())]


def _relative_file_names(dataset: fo.Dataset) -> dict[str, str]:
    ids = dataset.values("id")
    fps = dataset.values("filepath")
    if not fps:
        return {}
    common_root = Path(os.path.commonpath([str(Path(fp).resolve().parent) for fp in fps]))
    return {
        str(sid): Path(fp).resolve().relative_to(common_root).as_posix()
        for sid, fp in zip(ids, fps)
    }


def analyze_screening(dataset: fo.Dataset) -> dict[str, Any]:
    """Compute per-attribute agreement (exact % + Krippendorff's α), per-screener stats,
    and per-image consensus/disagreement flags for Quality Screening."""
    ensure_dataset_schema(dataset)
    schema = _infer_schema(dataset)
    rel_names = _relative_file_names(dataset)

    units_by_key: dict[str, list[list[Any]]] = {f["key"]: [] for f in schema}
    all_vals_by_key: dict[str, list[Any]] = {f["key"]: [] for f in schema}
    screened_imgs_by_key: dict[str, int] = {f["key"]: 0 for f in schema}
    exact_agree_by_key: dict[str, int] = {f["key"]: 0 for f in schema}
    multi_imgs_by_key: dict[str, int] = {f["key"]: 0 for f in schema}
    disagreed_by_key: dict[str, list[str]] = {f["key"]: [] for f in schema}

    entity_screened_counts: Counter[str] = Counter()
    entity_disagree_counts: Counter[str] = Counter()
    entity_multi_counts: Counter[str] = Counter()
    entity_sample_ids: dict[str, list[str]] = {}
    coverage_sample_ids: dict[str, list[str]] = {}

    # Pairwise overlap tracking: scope ("__all__" or attr key) -> (e1, e2) -> lists of sample IDs
    pair_shared: dict[str, dict[tuple[str, str], list[str]]] = {"__all__": {}}
    pair_disagreed: dict[str, dict[tuple[str, str], list[str]]] = {"__all__": {}}
    for f in schema:
        pair_shared[f["key"]] = {}
        pair_disagreed[f["key"]] = {}

    per_image: list[dict[str, Any]] = []
    disagreed_sample_ids: list[str] = []
    unscreened_sample_ids: list[str] = []

    for sample in dataset:
        sid = str(sample.id)
        smap = sample[SCREENING_FIELD] or {}
        if not isinstance(smap, dict):
            smap = {}
        active_entities = {
            eid: vals for eid, vals in smap.items() if isinstance(vals, dict) and vals
        }
        cov_key = str(len(active_entities))
        coverage_sample_ids.setdefault(cov_key, []).append(sid)

        if not active_entities:
            unscreened_sample_ids.append(sid)
        for eid in active_entities:
            entity_screened_counts[eid] += 1
            entity_sample_ids.setdefault(eid, []).append(sid)

        img_has_disagreement = False
        attr_summary: dict[str, dict[str, Any]] = {}
        norm_by_ent: dict[str, dict[str, Any]] = {eid: {} for eid in active_entities}

        for field in schema:
            key = field["key"]
            ftype = field["type"]
            ent_vals = [
                (eid, _normalize_val(vals[key], ftype))
                for eid, vals in active_entities.items()
                if key in vals and vals[key] is not None
            ]
            for eid, nv in ent_vals:
                norm_by_ent[eid][key] = nv

            raw_vals = [v for _, v in ent_vals]
            if not raw_vals:
                attr_summary[key] = {"consensus": None, "status": "empty", "n_screeners": 0}
                continue

            screened_imgs_by_key[key] += 1
            all_vals_by_key[key].extend(raw_vals)
            cons = _consensus_value(raw_vals, ftype)

            if len(raw_vals) == 1:
                attr_summary[key] = {"consensus": cons, "status": "single", "n_screeners": 1}
            else:
                multi_imgs_by_key[key] += 1
                units_by_key[key].append(raw_vals)
                agreed = len(set(raw_vals)) == 1
                if agreed:
                    exact_agree_by_key[key] += 1
                    status = "agree"
                else:
                    img_has_disagreement = True
                    disagreed_by_key[key].append(sid)
                    status = "disagree"
                attr_summary[key] = {
                    "consensus": cons,
                    "status": status,
                    "n_screeners": len(raw_vals),
                }
                for eid, v in ent_vals:
                    entity_multi_counts[eid] += 1
                    if not agreed and v != cons:
                        entity_disagree_counts[eid] += 1

        # Pairwise screener overlap & disagreement tracking on this sample
        sorted_eids = sorted(active_entities.keys())
        for i in range(len(sorted_eids)):
            for j in range(i + 1, len(sorted_eids)):
                e1, e2 = sorted_eids[i], sorted_eids[j]
                pair = (e1, e2)
                m1, m2 = norm_by_ent[e1], norm_by_ent[e2]
                common_keys = [k for k in m1 if k in m2]
                if common_keys:
                    pair_shared["__all__"].setdefault(pair, []).append(sid)
                    any_diff = False
                    for k in common_keys:
                        pair_shared[k].setdefault(pair, []).append(sid)
                        if m1[k] != m2[k]:
                            any_diff = True
                            pair_disagreed[k].setdefault(pair, []).append(sid)
                    if any_diff:
                        pair_disagreed["__all__"].setdefault(pair, []).append(sid)

        if img_has_disagreement:
            disagreed_sample_ids.append(sid)

        per_image.append(
            {
                "sample_id": sid,
                "file_name": rel_names.get(sid, Path(sample.filepath).name),
                "screener_count": len(active_entities),
                "screeners": sorted_eids,
                "has_disagreement": img_has_disagreement,
                "attributes": attr_summary,
            }
        )

    attributes_report: dict[str, dict[str, Any]] = {}
    for field in schema:
        key = field["key"]
        ftype = field["type"]
        multi_n = multi_imgs_by_key[key]
        exact = round(exact_agree_by_key[key] / multi_n, 4) if multi_n > 0 else None
        alpha = _krippendorff_alpha(units_by_key[key], ftype)
        vals = all_vals_by_key[key]
        if ftype == "number" and vals:
            dist: Any = {
                "min": min(vals),
                "median": round(float(median(vals)), 4),
                "max": max(vals),
            }
        elif ftype == "multi_choice":
            c: Counter[str] = Counter()
            for tup in vals:
                c.update(tup)
            dist = dict(c.most_common())
        else:
            dist = {str(k): v for k, v in Counter(vals).most_common()}

        attributes_report[key] = {
            "label": field.get("label", key),
            "type": ftype,
            "screened_images": screened_imgs_by_key[key],
            "multi_screened_images": multi_n,
            "exact_agreement": exact,
            "krippendorff_alpha": alpha,
            "disagreed_images": len(disagreed_by_key[key]),
            "disagreed_sample_ids": disagreed_by_key[key],
            "distribution": dist,
        }

    # Build symmetric pairwise overlap matrices (overall + per-attribute)
    all_screeners = sorted(entity_screened_counts.keys())
    pairwise_overlap: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for scope, shared_map in pair_shared.items():
        dis_map = pair_disagreed[scope]
        matrix: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in all_screeners}
        for (e1, e2), sids in shared_map.items():
            dis_sids = dis_map.get((e1, e2), [])
            n_shared = len(sids)
            agree_rate = round((n_shared - len(dis_sids)) / n_shared, 4) if n_shared > 0 else None
            entry = {
                "shared_images": n_shared,
                "disagreed_images": len(dis_sids),
                "exact_agreement": agree_rate,
                "shared_sample_ids": list(sids),
                "disagreed_sample_ids": list(dis_sids),
            }
            matrix[e1][e2] = entry
            matrix[e2][e1] = entry
        pairwise_overlap[scope] = matrix

    entities_report = {
        eid: {
            "screened_images": cnt,
            "multi_rated_fields": entity_multi_counts[eid],
            "off_consensus_rate": (
                round(entity_disagree_counts[eid] / entity_multi_counts[eid], 4)
                if entity_multi_counts[eid] > 0
                else None
            ),
            "sample_ids": entity_sample_ids.get(eid, []),
        }
        for eid, cnt in sorted(entity_screened_counts.items())
    }

    return {
        "dataset": dataset.name,
        "total_images": len(dataset),
        "screened_images": len(dataset) - len(unscreened_sample_ids),
        "unscreened_images": len(unscreened_sample_ids),
        "disagreed_images": len(disagreed_sample_ids),
        "disagreed_sample_ids": disagreed_sample_ids,
        "coverage_sample_ids": dict(sorted(coverage_sample_ids.items(), key=lambda kv: int(kv[0]))),
        "pairwise_overlap": pairwise_overlap,
        "attributes": attributes_report,
        "entities": entities_report,
        "per_image": per_image,
    }


def _csv_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return ";".join(str(x) for x in val)
    return str(val)


def export_screening_tables(
    dataset: fo.Dataset,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Export Quality Screening data to tidy CSVs (`screening_long.csv`, `screening_consensus.csv`)
    and `screening_summary.json`."""
    summary = analyze_screening(dataset)
    schema = _infer_schema(dataset)
    attr_keys = [f["key"] for f in schema]
    rel_names = _relative_file_names(dataset)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Long format: one row per (image, entity_id)
    long_path = out_dir / "screening_long.csv"
    with long_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "file_name", "entity_id", *attr_keys])
        for sample in dataset:
            sid = str(sample.id)
            fname = rel_names.get(sid, Path(sample.filepath).name)
            smap = sample[SCREENING_FIELD] or {}
            if not isinstance(smap, dict):
                continue
            for eid in sorted(smap.keys()):
                vals = smap[eid]
                if not isinstance(vals, dict) or not vals:
                    continue
                writer.writerow([sid, fname, eid, *(_csv_cell(vals.get(k)) for k in attr_keys)])

    # 2. Consensus format: one row per image
    cons_path = out_dir / "screening_consensus.csv"
    with cons_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["sample_id", "file_name", "screener_count", "screeners", "has_disagreement"]
        for k in attr_keys:
            header.extend([f"{k}_consensus", f"{k}_status"])
        writer.writerow(header)
        for row in summary["per_image"]:
            cells = [
                row["sample_id"],
                row["file_name"],
                row["screener_count"],
                ";".join(row["screeners"]),
                row["has_disagreement"],
            ]
            for k in attr_keys:
                ainfo = row["attributes"].get(k, {})
                cells.extend([_csv_cell(ainfo.get("consensus")), ainfo.get("status", "empty")])
            writer.writerow(cells)

    # 3. JSON summary
    json_path = out_dir / "screening_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "long_csv": str(long_path),
        "consensus_csv": str(cons_path),
        "summary_json": str(json_path),
        "summary": summary,
    }
