from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


OFFICIAL_BRANCHES = {
    "H_rgb": "H_rgb_sn_residual",
    "H_geo": "H_geo_normal_subspace_deviation_v2_region",
    "H_geo_stable": "H_geo_stable_field",
    "H_cross_main": "C1_Relation_MLP_Memory",
    "H_cross_crossonly": "H_cross_crossonly_memory_residual",
    "H_cross_mapping_refined": "H_cross_rgb_to_geo_residual__mapping_residual_field",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fixed Workflow 6.4 output artifacts.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="Write metrics.json into output_dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_output_dir(args.output_dir)
    if args.write:
        write_json(args.output_dir / "metrics.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def summarize_output_dir(output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    metadata = read_json(output_dir / "metadata.json")
    metrics = read_json(output_dir / "metrics.json")
    validation = read_json(output_dir / "workflow6_4_extended_multisample_validation.json")
    repaired = read_json(output_dir / "innovation_point1_repaired_evidence_table.json")
    geo_repair = read_json(output_dir / "h_geo_stability_repair_ablation.json")
    crossonly = read_json(output_dir / "h_cross_crossonly_residual_ablation.json")
    mapping = read_json(output_dir / "h_cross_mapping_localization_refinement.json")
    role = read_json(output_dir / "h_cross_role_separation_report.json")
    category_rows = category_metric_rows(validation, geo_repair, crossonly, mapping, repaired, metrics)
    artifact_status = {
        "metadata.json": (output_dir / "metadata.json").exists(),
        "metrics.json": (output_dir / "metrics.json").exists(),
        "maps.npz": (output_dir / "maps.npz").exists(),
        "report.md": (output_dir / "report.md").exists(),
    }
    return {
        "output_dir": str(output_dir),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "workflow": metadata.get("workflow", metrics.get("workflow", "workflow6_4_official_repaired_baseline")),
        "categories": metadata.get("categories", validation.get("config", {}).get("categories", [])),
        "query_count": metadata.get("query_count", validation.get("counts", {}).get("queries")),
        "support_shots": metadata.get("support_shots", validation.get("config", {}).get("support_shots")),
        "support_repeats": metadata.get("support_repeats", validation.get("config", {}).get("support_repeats")),
        "eval_max_sides": metadata.get("eval_max_sides", validation.get("config", {}).get("eval_max_sides")),
        "official_branches": OFFICIAL_BRANCHES,
        "artifact_status": artifact_status,
        "artifact_status_pass": all(artifact_status.values()),
        "validation_status": validation.get("overall_status", metrics.get("validation_status", "not_available")),
        "innovation_point1_status": repaired.get("current_status", metrics.get("innovation_point1_status", "not_available")),
        "h_cross_main": role.get("H_cross_main", metrics.get("h_cross_role", {"branch": "C1_Relation_MLP_Memory"})),
        "h_geo_repair_best": geo_repair.get("best_variant_overall", metrics.get("h_geo_repair", {}).get("best", {})),
        "h_cross_crossonly_best": crossonly.get("best_crossonly_candidate", metrics.get("h_cross_crossonly", {}).get("best", {})),
        "h_cross_mapping_best": mapping.get("best_mapping_refinement_candidate", metrics.get("h_cross_mapping_refinement", {}).get("best", {})),
        "category_metrics": category_rows,
        "failure_log": validation.get("failure_cases", metrics.get("failure_log", [])),
    }


def category_metric_rows(
    validation: dict[str, Any],
    geo_repair: dict[str, Any],
    crossonly: dict[str, Any],
    mapping: dict[str, Any],
    repaired: dict[str, Any],
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in validation.get("per_category_metrics", metrics.get("category_by_map", [])):
        category = str(row.get("category", "unknown"))
        name = str(row.get("map", row.get("evidence", "unknown")))
        slot = rows.setdefault(category, {"category": category})
        prefix = map_prefix(name)
        if not prefix:
            continue
        copy_metrics(slot, prefix, row)
    for source, prefix in (
        (geo_repair.get("category_variant_summary", []), "H_geo_repair"),
        (crossonly.get("category_variant_summary", []), "H_cross_crossonly"),
        (mapping.get("category_variant_summary", []), "H_cross_mapping_refined"),
    ):
        for row in source:
            category = str(row.get("category", "unknown"))
            slot = rows.setdefault(category, {"category": category})
            variant = str(row.get("variant", ""))
            if prefix == "H_geo_repair" and variant != OFFICIAL_BRANCHES["H_geo"]:
                continue
            if prefix == "H_cross_crossonly" and variant != OFFICIAL_BRANCHES["H_cross_crossonly"]:
                continue
            if prefix == "H_cross_mapping_refined" and variant != OFFICIAL_BRANCHES["H_cross_mapping_refined"]:
                continue
            copy_metrics(slot, prefix, row)
    caveats = caveat_lookup(repaired)
    for category, slot in rows.items():
        slot["category_caveat"] = caveats.get(category, default_caveat(category))
    return [rows[key] for key in sorted(rows)]


def map_prefix(name: str) -> str | None:
    if name == OFFICIAL_BRANCHES["H_rgb"]:
        return "H_rgb"
    if name == "H_geo_region_sn_residual":
        return "H_geo_region"
    if name == OFFICIAL_BRANCHES["H_cross_main"]:
        return "H_cross_main"
    return None


def copy_metrics(target: dict[str, Any], prefix: str, row: dict[str, Any]) -> None:
    for src, dst in (
        ("image_AUROC", "image_AUROC"),
        ("AUROC_mean", "pixel_AUROC"),
        ("AUROC", "pixel_AUROC"),
        ("AUPRO_mean", "AUPRO"),
        ("AUPRO", "AUPRO"),
        ("Top5_mean", "Top5"),
        ("Top5", "Top5"),
        ("AP_mean", "AP"),
        ("AP", "AP"),
        ("RGB_R2_mean", "RGB_R2"),
        ("Geo_R2_mean", "Geo_R2"),
        ("leakage_mean", "leakage"),
        ("max_Pearson_mean", "max_Pearson"),
        ("unique_hit_mean", "unique_hit"),
    ):
        if src in row and f"{prefix}_{dst}" not in target:
            target[f"{prefix}_{dst}"] = row.get(src)
    target.setdefault(f"{prefix}_AP", "not_available")


def caveat_lookup(repaired: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in repaired.get("evidence_rows", []):
        for item in row.get("category_wise_pass_fail", []):
            category = str(item.get("category", "unknown"))
            if not bool(item.get("pass", False)):
                out[category] = "partial evidence for at least one official branch"
    return out


def default_caveat(category: str) -> str:
    if category == "cable_gland":
        return "keep missing depth / boundary artifact caveat"
    return "none recorded"


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
