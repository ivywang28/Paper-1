from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent
FCEA_DIR = ROOT / "experiments" / "fcea_feature_level"
BASE_EXP_DIR = ROOT / "experiments"
for import_path in (str(MODULE_DIR), str(FCEA_DIR), str(BASE_EXP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from dataset import build_records as build_feature_records, route_from_scores, route_from_semantic  # type: ignore  # noqa: E402
from evaluate import route_metrics  # type: ignore  # noqa: E402
from reliability import FeatureReliabilityArbitrator  # type: ignore  # noqa: E402
from run_region_structure_fcea import (  # type: ignore  # noqa: E402
    RegionLabeler,
    RegionMLRouter,
    RegionStructureArbitrator,
    calibrate_do_no_harm_router,
    descriptor_from_row,
    do_no_harm_predictions,
    feature_records,
    fixed_route,
    read_jsonl,
    split_records,
)


KEY_METHODS = [
    "rgb_only",
    "geometry_only",
    "shared_fusion_only",
    "semantic_prior",
    "evidence_dominant",
    "current_weak_feature_fcea",
    "region_structure_arbitration",
    "region_forest_router",
    "validated_do_no_harm_forest",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def semantic_prior(records) -> list[str]:
    return [route_from_semantic(record.defect_semantic) for record in records]


def evidence_dominant(records) -> list[str]:
    return [route_from_scores(record.evidence_scores[0], record.evidence_scores[1]) for record in records]


def evaluate_split(
    records,
    split_type: str,
    holdout: str,
    seed: int,
    val_ratio: float,
    alpha: float,
):
    train_records, test_records, _split_labeler = split_records(
        records,
        split_mode="category_holdout" if split_type == "category" else "region_holdout",
        train_ratio=0.7,
        holdout_categories=[holdout] if split_type == "category" else [],
        holdout_regions=[holdout] if split_type == "region" else [],
        seed=seed,
    )
    if not train_records or not test_records:
        raise ValueError(f"Empty split for {split_type}:{holdout}")

    region_model = RegionStructureArbitrator(alpha=alpha).fit(train_records)
    weak_model = FeatureReliabilityArbitrator(alpha=alpha).fit(feature_records(train_records))
    forest_router = RegionMLRouter("forest", seed=seed).fit(train_records)

    calibration_train, calibration_val = split_calibration_train_val(train_records, val_ratio, seed)
    calibrated_forest = RegionMLRouter("forest", seed=seed).fit(calibration_train)
    calibration = calibrate_do_no_harm_router(calibrated_forest, calibration_val)
    validated_pred, _confidence, actions = do_no_harm_predictions(
        calibrated_forest,
        test_records,
        threshold=float(calibration["threshold"]),
    )

    predictions = {
        "rgb_only": fixed_route(test_records, "rgb"),
        "geometry_only": fixed_route(test_records, "geometry"),
        "shared_fusion_only": fixed_route(test_records, "shared"),
        "semantic_prior": semantic_prior(test_records),
        "evidence_dominant": evidence_dominant(test_records),
        "current_weak_feature_fcea": [
            weak_model.predict_arbitrated(record.feature_record) for record in test_records
        ],
        "region_structure_arbitration": [region_model.predict(record) for record in test_records],
        "region_forest_router": forest_router.predict(test_records),
        "validated_do_no_harm_forest": validated_pred,
    }
    metrics = {
        name: route_metrics(feature_records(test_records), pred)
        for name, pred in predictions.items()
    }
    split_info = {
        "split_type": split_type,
        "holdout": holdout,
        "train_rows": len(train_records),
        "test_rows": len(test_records),
        "calibration_train_rows": len(calibration_train),
        "calibration_val_rows": len(calibration_val),
        "threshold": float(calibration["threshold"]),
        "test_override_rate": sum(1 for action in actions if action == "override") / max(1, len(actions)),
        "surface_counts_test": dict(Counter(region_model.labeler.label(record).surface_bin for record in test_records)),
    }
    return split_info, metrics


def split_calibration_train_val(records, val_ratio: float, seed: int):
    # Imported lazily from the single-run module's public helper namespace.
    from run_region_structure_fcea import split_calibration_records  # type: ignore

    return split_calibration_records(records, val_ratio, seed)


def summarize_metrics(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["split_type"], row["method"])].append(row)

    summary_rows = []
    for (split_type, method), vals in sorted(groups.items()):
        pauroc = np.asarray([float(row["mean_selected_pauroc"]) for row in vals], dtype=np.float32)
        regret = np.asarray([float(row["mean_regret"]) for row in vals], dtype=np.float32)
        overtrust = np.asarray([float(row["structure_overtrust_rate"]) for row in vals], dtype=np.float32)
        delta = np.asarray([float(row["delta_vs_evidence_dominant"]) for row in vals], dtype=np.float32)
        summary_rows.append(
            {
                "split_type": split_type,
                "method": method,
                "n_splits": len(vals),
                "mean_pauroc": float(pauroc.mean()),
                "std_pauroc": float(pauroc.std()),
                "mean_regret": float(regret.mean()),
                "mean_structure_overtrust": float(overtrust.mean()),
                "mean_delta_vs_evidence_dominant": float(delta.mean()),
                "win_rate_vs_evidence_dominant": float((delta > 0).mean()),
            }
        )
    return summary_rows


def region_route_distribution(records) -> list[dict]:
    labeler = RegionLabeler().fit(records)
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        label = labeler.label(record)
        counters[label.surface_bin][record.oracle_route] += 1
    rows = []
    for region, counter in sorted(counters.items()):
        total = sum(counter.values())
        rows.append(
            {
                "region_family": region,
                "n": total,
                "rgb_best": counter.get("rgb", 0),
                "geometry_best": counter.get("geometry", 0),
                "shared_best": counter.get("shared", 0),
                "rgb_frac": counter.get("rgb", 0) / max(1, total),
                "geometry_frac": counter.get("geometry", 0) / max(1, total),
                "shared_frac": counter.get("shared", 0) / max(1, total),
            }
        )
    return rows


def defect_route_distribution(records) -> list[dict]:
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    quality_sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for record in records:
        counters[record.defect_label][record.oracle_route] += 1
        q = quality_sums[record.defect_label]
        q[0] += record.quality_scores[0]
        q[1] += record.quality_scores[1]
        q[2] += record.quality_scores[2]
        q[3] += 1.0
    rows = []
    for defect, counter in sorted(counters.items()):
        total = sum(counter.values())
        q = quality_sums[defect]
        rows.append(
            {
                "defect_label": defect,
                "n": total,
                "rgb_best": counter.get("rgb", 0),
                "geometry_best": counter.get("geometry", 0),
                "shared_best": counter.get("shared", 0),
                "mean_rgb_pauroc": q[0] / max(1.0, q[3]),
                "mean_depth_pauroc": q[1] / max(1.0, q[3]),
                "mean_fusion_pauroc": q[2] / max(1.0, q[3]),
            }
        )
    return rows


def markdown_report(path: Path, config: dict, summary_rows: list[dict], split_rows: list[dict]) -> None:
    by_key = {(row["split_type"], row["method"]): row for row in summary_rows}

    def metric_line(split_type: str, method: str) -> str:
        row = by_key[(split_type, method)]
        return (
            f"| {method} | {row['mean_pauroc']:.4f} | {row['mean_delta_vs_evidence_dominant']:.4f} | "
            f"{row['win_rate_vs_evidence_dominant']:.2f} | {row['mean_structure_overtrust']:.4f} |"
        )

    lines = [
        "# Region-Structure Stability Sweep",
        "",
        "This report checks whether the region-structure evidence arbitration claim is stable across multiple public-data splits.",
        "",
        "## Configuration",
        "",
        f"- Semantic pairs: {config['semantic_pairs']}",
        f"- Categories checked: {', '.join(config['categories'])}",
        f"- Region families checked: {', '.join(config['regions'])}",
        f"- Validation ratio: {config['val_ratio']}",
        "",
        "## Category-Holdout Summary",
        "",
        "| Method | Mean P-AUROC | Delta vs Evidence | Win Rate | Mean Structure Overtrust |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in KEY_METHODS:
        lines.append(metric_line("category", method))
    lines.extend(
        [
            "",
            "## Region-Holdout Summary",
            "",
            "| Method | Mean P-AUROC | Delta vs Evidence | Win Rate | Mean Structure Overtrust |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in KEY_METHODS:
        lines.append(metric_line("region", method))

    v_method = "validated_do_no_harm_forest"
    category_row = by_key[("category", v_method)]
    region_row = by_key[("region", v_method)]
    lines.extend(
        [
            "",
            "## Paper-Story Interpretation",
            "",
            f"- Category transfer: `{v_method}` has mean delta {category_row['mean_delta_vs_evidence_dominant']:.4f} and win rate {category_row['win_rate_vs_evidence_dominant']:.2f} against `evidence_dominant`.",
            f"- Region transfer: `{v_method}` has mean delta {region_row['mean_delta_vs_evidence_dominant']:.4f} and win rate {region_row['win_rate_vs_evidence_dominant']:.2f} against `evidence_dominant`.",
            "- A broad claim of general unseen-object superiority is only justified if category mean delta is positive and win rate is consistently high.",
            "- A narrower structure-region reliability claim is justified if region mean delta is positive and structure overtrust is reduced.",
            "",
            "## Per-Split Evidence",
            "",
            "| Split | Holdout | Evidence P-AUROC | Validated P-AUROC | Delta | Validated Overtrust | Override Rate |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    evidence_by_split = {
        (row["split_type"], row["holdout"]): row
        for row in split_rows
        if row["method"] == "evidence_dominant"
    }
    for row in split_rows:
        if row["method"] != v_method:
            continue
        evidence = evidence_by_split[(row["split_type"], row["holdout"])]
        lines.append(
            f"| {row['split_type']} | {row['holdout']} | {float(evidence['mean_selected_pauroc']):.4f} | "
            f"{float(row['mean_selected_pauroc']):.4f} | {float(row['delta_vs_evidence_dominant']):.4f} | "
            f"{float(row['structure_overtrust_rate']):.4f} | {float(row['test_override_rate']):.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-split stability checks for region-structure FCEA.")
    parser.add_argument("--semantic-pairs", type=Path, default=Path("outputs/semantic_pair_minival/semantic_pairs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/region_structure_fcea_stability_sweep"))
    parser.add_argument("--categories", nargs="*", default=[])
    parser.add_argument("--regions", nargs="*", default=["smooth", "structured", "rough"])
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.25)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.semantic_pairs)
    f_records = build_feature_records(rows)
    feature_by_id = {record.sample_id: record for record in f_records}
    records = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        if sample_id in feature_by_id:
            records.append(descriptor_from_row(row, feature_by_id[sample_id], args.grid))
    if len(records) < 4:
        raise ValueError("Need at least 4 region descriptors.")

    categories = args.categories or sorted({record.object_class for record in records})
    regions = args.regions

    split_rows: list[dict] = []
    for split_type, holdouts in (("category", categories), ("region", regions)):
        for holdout in holdouts:
            split_info, metrics = evaluate_split(
                records,
                split_type=split_type,
                holdout=holdout,
                seed=args.seed,
                val_ratio=args.val_ratio,
                alpha=args.alpha,
            )
            evidence = metrics["evidence_dominant"]["mean_selected_pauroc"]
            for method in KEY_METHODS:
                vals = metrics[method]
                split_rows.append(
                    {
                        **split_info,
                        "method": method,
                        **vals,
                        "delta_vs_evidence_dominant": vals["mean_selected_pauroc"] - evidence,
                    }
                )
            print(f"Finished {split_type}:{holdout}")

    summary_rows = summarize_metrics(split_rows)
    write_csv(args.out_dir / "split_metrics.csv", split_rows)
    write_csv(args.out_dir / "summary_metrics.csv", summary_rows)
    write_csv(args.out_dir / "region_route_distribution.csv", region_route_distribution(records))
    write_csv(args.out_dir / "defect_route_distribution.csv", defect_route_distribution(records))

    config = {
        "semantic_pairs": str(args.semantic_pairs),
        "out_dir": str(args.out_dir),
        "categories": list(categories),
        "regions": list(regions),
        "grid": args.grid,
        "seed": args.seed,
        "alpha": args.alpha,
        "val_ratio": args.val_ratio,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "rows": len(records),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    markdown_report(args.out_dir / "stability_report.md", config, summary_rows, split_rows)
    print(f"Report: {(args.out_dir / 'stability_report.md').resolve()}")


if __name__ == "__main__":
    main()
