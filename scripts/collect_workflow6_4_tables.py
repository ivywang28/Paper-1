from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_workflow6_4_outputs import OFFICIAL_BRANCHES, summarize_output_dir


FULL_CATEGORIES = [
    "bagel",
    "cable_gland",
    "carrot",
    "cookie",
    "dowel",
    "foam",
    "peach",
    "potato",
    "rope",
    "tire",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Workflow 6.4 category outputs into benchmark tables.")
    parser.add_argument("--results_dir", type=Path, default=Path("results/workflow6_4_full_mvtec3d"))
    parser.add_argument("--category_root", type=Path, default=None)
    parser.add_argument("--categories", nargs="*", default=FULL_CATEGORIES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    category_root = args.category_root or results_dir / "categories"
    results_dir.mkdir(parents=True, exist_ok=True)
    category_metrics: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []
    caveat_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = read_jsonl(results_dir / "failure_log.jsonl")
    run_failed_categories = {
        str(row.get("category"))
        for row in failures
        if row.get("stage") == "run_category"
    }
    for category in args.categories:
        if category in run_failed_categories:
            continue
        out_dir = category_root / category
        if not out_dir.exists():
            failures.append({"category": category, "stage": "collect", "reason": "category output directory missing", "output_dir": str(out_dir)})
            continue
        summary = summarize_output_dir(out_dir)
        if summary.get("failure_log"):
            failures.extend({"category": category, **row} for row in summary.get("failure_log", []))
        matched = [row for row in summary.get("category_metrics", []) if row.get("category") == category]
        if not matched:
            failures.append({"category": category, "stage": "collect", "reason": "no category metrics found", "output_dir": str(out_dir)})
            continue
        row = matched[0]
        row["output_dir"] = str(out_dir)
        row["runtime"] = runtime_value(summary)
        row["memory"] = memory_value(summary)
        category_metrics.append(row)
        caveat_rows.append({"category": category, "category_caveat": row.get("category_caveat", "none recorded"), "output_dir": str(out_dir)})
        for evidence in summary.get("official_branches", OFFICIAL_BRANCHES).values():
            decomposition_rows.append(decomposition_row(category, evidence, summary, row))
    overall = overall_metrics(category_metrics, failures, args.categories)
    write_json(results_dir / "category_metrics.json", category_metrics)
    write_json(results_dir / "overall_metrics.json", overall)
    write_json(results_dir / "evidence_decomposition_table.json", decomposition_rows)
    write_json(results_dir / "category_caveat_table.json", caveat_rows)
    write_json(results_dir / "failure_log.json", failures)
    (results_dir / "full_benchmark_report.md").write_text(report_text(overall, category_metrics, caveat_rows, failures), encoding="utf-8")
    print(json.dumps({"results_dir": str(results_dir), "categories_collected": len(category_metrics), "failure_count": len(failures)}, indent=2, ensure_ascii=False))


def decomposition_row(category: str, evidence: str, summary: dict[str, Any], category_row: dict[str, Any]) -> dict[str, Any]:
    prefix = prefix_for_evidence(evidence)
    return {
        "category": category,
        "evidence": evidence,
        "pixel_AUROC": category_row.get(f"{prefix}_pixel_AUROC"),
        "AUPRO": category_row.get(f"{prefix}_AUPRO"),
        "Top5": category_row.get(f"{prefix}_Top5"),
        "AP": category_row.get(f"{prefix}_AP", "not_available"),
        "R2_or_RGB_R2": category_row.get(f"{prefix}_RGB_R2", category_row.get(f"{prefix}_Geo_R2")),
        "leakage": category_row.get(f"{prefix}_leakage"),
        "max_Pearson": category_row.get(f"{prefix}_max_Pearson"),
        "unique_hit": category_row.get(f"{prefix}_unique_hit"),
        "role": role_for_evidence(evidence),
        "h_cross_main": summary.get("h_cross_main", {}).get("branch") == evidence,
    }


def prefix_for_evidence(evidence: str) -> str:
    if evidence == OFFICIAL_BRANCHES["H_geo"]:
        return "H_geo_repair"
    for prefix, name in OFFICIAL_BRANCHES.items():
        if evidence == name:
            return prefix
    return evidence


def role_for_evidence(evidence: str) -> str:
    if evidence == OFFICIAL_BRANCHES["H_cross_main"]:
        return "main H_cross localization"
    if evidence == OFFICIAL_BRANCHES["H_cross_crossonly"]:
        return "decomposition-oriented H_cross diagnostic"
    if evidence == OFFICIAL_BRANCHES["H_cross_mapping_refined"]:
        return "mapping-refined H_cross diagnostic"
    if evidence in {OFFICIAL_BRANCHES["H_geo"], OFFICIAL_BRANCHES["H_geo_stable"]}:
        return "H_geo diagnostic repair"
    return "official residual evidence"


def overall_metrics(rows: list[dict[str, Any]], failures: list[dict[str, Any]], expected_categories: list[str]) -> dict[str, Any]:
    metric_keys = sorted({key for row in rows for key in row if key.endswith(("_pixel_AUROC", "_AUPRO", "_Top5", "_RGB_R2", "_leakage", "_max_Pearson", "_unique_hit"))})
    means = {key: mean([row.get(key) for row in rows]) for key in metric_keys}
    covered = sorted({str(row.get("category")) for row in rows})
    return {
        "workflow": "workflow6_4_official_repaired_baseline_full_mvtec3d",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "expected_categories": expected_categories,
        "covered_categories": covered,
        "category_coverage": f"{len(covered)}/{len(expected_categories)}",
        "all_10_categories_covered": len(set(covered) & set(expected_categories)) == len(expected_categories),
        "mean_results": means,
        "failure_count": len(failures),
        "failures_present": bool(failures),
        "scope_lock": {
            "no_final_fusion": True,
            "no_router_or_gating": True,
            "no_text_anchor": True,
            "no_new_geo_backbone": True,
            "no_diffusion_REF_or_CFA": True,
            "no_test_set_tuning": True,
        },
    }


def report_text(overall: dict[str, Any], rows: list[dict[str, Any]], caveats: list[dict[str, Any]], failures: list[dict[str, Any]]) -> str:
    lines = [
        "# Workflow 6.4 Full MVTec 3D-AD Benchmark",
        "",
        f"- Category coverage: {overall.get('category_coverage')}.",
        f"- Failures: {overall.get('failure_count')}.",
        f"- All 10 categories covered: {overall.get('all_10_categories_covered')}.",
        "",
        "## Category Metrics",
    ]
    for row in rows:
        lines.append(f"- {row.get('category')}: H_rgb AUPRO={fmt(row.get('H_rgb_AUPRO'))}, H_geo repair AUPRO={fmt(row.get('H_geo_repair_AUPRO'))}, cross-only AUPRO={fmt(row.get('H_cross_crossonly_AUPRO'))}.")
    lines.extend(["", "## Category Caveats"])
    for row in caveats:
        lines.append(f"- {row.get('category')}: {row.get('category_caveat')}.")
    lines.extend(["", "## Failure Log"])
    if failures:
        for row in failures[:100]:
            lines.append(f"- {row.get('category')}: {row.get('stage')} - {row.get('reason')}.")
    else:
        lines.append("- No failures recorded.")
    lines.extend(
        [
            "",
            "## Scope Lock",
            "- C1_Relation_MLP_Memory remains H_cross_main.",
            "- No final fusion, router/gating, text anchor, new Geo backbone, diffusion REF/CFA, or test-set tuning.",
        ]
    )
    return "\n".join(lines) + "\n"


def runtime_value(summary: dict[str, Any]) -> Any:
    return summary.get("runtime", "not_recorded")


def memory_value(summary: dict[str, Any]) -> Any:
    return summary.get("memory", "not_recorded")


def mean(values: list[Any]) -> float | str:
    nums = []
    for value in values:
        try:
            val = float(value)
        except Exception:
            continue
        if val == val:
            nums.append(val)
    return sum(nums) / len(nums) if nums else "not_available"


def fmt(value: Any) -> str:
    try:
        val = float(value)
    except Exception:
        return "nan"
    return f"{val:.4f}" if val == val else "nan"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"stage": "read_failure_log", "reason": "invalid jsonl line", "line": line})
    return rows


if __name__ == "__main__":
    main()
