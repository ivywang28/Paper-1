from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from dataset import (
    ROUTES,
    build_records,
    feature_source_counts,
    read_jsonl,
    route_counts,
    split_records,
)
from evaluate import confusion_rows, grouped_metrics, route_metrics, write_csv
from reliability import (
    FeatureReliabilityArbitrator,
    evidence_dominant_route,
    semantic_prior_route,
)


def fixed_route(records, route: str) -> list[str]:
    return [route for _record in records]


def write_report(
    path: Path,
    config: dict,
    train_records,
    test_records,
    methods: dict[str, dict],
    feature_sources: dict[str, int],
    tuned_weight: float,
) -> None:
    lines = [
        "# Feature-Level FCEA Probe",
        "",
        "This experiment checks whether manufacturing-feature-level evidence arbitration is a better fit for the current paper story than object-class routing.",
        "",
        "## Data",
        "",
        f"- Train rows: {len(train_records)}",
        f"- Test rows: {len(test_records)}",
        f"- Split mode: {config['split_mode']}",
        f"- Holdout categories: {', '.join(config['holdout_categories']) if config['holdout_categories'] else '(auto/none)'}",
        f"- Holdout features: {', '.join(config['holdout_features']) if config['holdout_features'] else '(auto/none)'}",
        f"- Tuned evidence weight: {tuned_weight:.3f}",
        "",
        "## Feature Source",
        "",
        "| Source | Count |",
        "|---|---:|",
    ]
    for source, count in sorted(feature_sources.items()):
        lines.append(f"| {source} | {count} |")
    lines.extend(
        [
            "",
            "## Route Distribution",
            "",
            "| Split | RGB | Geometry | Shared |",
            "|---|---:|---:|---:|",
        ]
    )
    train_counts = route_counts(train_records)
    test_counts = route_counts(test_records)
    lines.append(f"| train | {train_counts.get('rgb', 0)} | {train_counts.get('geometry', 0)} | {train_counts.get('shared', 0)} |")
    lines.append(f"| test | {test_counts.get('rgb', 0)} | {test_counts.get('geometry', 0)} | {test_counts.get('shared', 0)} |")
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Method | Route Acc | Bal Acc | Selected P-AUROC | Oracle P-AUROC | Regret | Structure Overtrust | Structure Regret |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, vals in methods.items():
        lines.append(
            f"| {name} | {vals['route_accuracy']:.4f} | {vals['route_balanced_accuracy']:.4f} | "
            f"{vals['mean_selected_pauroc']:.4f} | {vals['mean_oracle_pauroc']:.4f} | "
            f"{vals['mean_regret']:.4f} | {vals['structure_overtrust_rate']:.4f} | "
            f"{vals['structure_subset_regret']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Public MVTec 3D-AD rows do not provide real machining feature labels, so this smoke run may rely on weak feature heuristics.",
            "- Structure overtrust is a proxy metric, not a pixel-level normal-structure false-positive rate.",
            "- The route target is still derived from patch AUROC, so this is a diagnostic bridge toward the final region-level method.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature-level FCEA diagnostics without object-class routing.")
    parser.add_argument("--semantic-pairs", type=Path, default=Path("outputs/semantic_pair_minival/semantic_pairs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/fcea_feature_level_smoke"))
    parser.add_argument("--split-mode", choices=["random", "category_holdout", "feature_holdout"], default="category_holdout")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--holdout-categories", nargs="*", default=[])
    parser.add_argument("--holdout-features", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = build_records(read_jsonl(args.semantic_pairs))
    if len(records) < 4:
        raise ValueError("Need at least 4 valid feature records.")
    train_records, test_records = split_records(
        records,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        holdout_categories=args.holdout_categories,
        holdout_features=args.holdout_features,
        seed=args.seed,
    )
    if not train_records or not test_records:
        raise ValueError("Train/test split produced an empty split.")

    model = FeatureReliabilityArbitrator(alpha=args.alpha).fit(train_records)
    predictions = {
        "rgb_only": fixed_route(test_records, "rgb"),
        "geometry_only": fixed_route(test_records, "geometry"),
        "shared_fusion_only": fixed_route(test_records, "shared"),
        "semantic_prior": [semantic_prior_route(record) for record in test_records],
        "evidence_dominant": [evidence_dominant_route(record) for record in test_records],
        "feature_prior": [model.predict_prior(record) for record in test_records],
        "feature_evidence_arbitration": [model.predict_arbitrated(record) for record in test_records],
    }
    methods = {name: route_metrics(test_records, routes) for name, routes in predictions.items()}

    prediction_rows = []
    for record, route in zip(test_records, predictions["feature_evidence_arbitration"]):
        detail = model.prediction_detail(record)
        prediction_rows.append(
            {
                "sample_id": record.sample_id,
                "object_class": record.object_class,
                "defect_label": record.defect_label,
                "defect_semantic": record.defect_semantic,
                "feature_type": record.feature_type,
                "feature_source": record.feature_source,
                "structure_sensitive": int(record.structure_sensitive),
                "oracle_route": record.oracle_route,
                "rgb_patch_auroc": f"{record.quality_scores[0]:.6f}",
                "depth_patch_auroc": f"{record.quality_scores[1]:.6f}",
                "fusion_patch_auroc": f"{record.quality_scores[2]:.6f}",
                "rgb_score": f"{record.evidence_scores[0]:.6f}",
                "depth_score": f"{record.evidence_scores[1]:.6f}",
                "semantic_prior": predictions["semantic_prior"][len(prediction_rows)],
                "evidence_dominant": predictions["evidence_dominant"][len(prediction_rows)],
                "feature_prior": predictions["feature_prior"][len(prediction_rows)],
                "feature_evidence_arbitration": route,
                **detail,
            }
        )

    metric_rows = [{"method": name, **vals} for name, vals in methods.items()]
    write_csv(args.out_dir / "metrics_table.csv", metric_rows)
    write_csv(args.out_dir / "predictions.csv", prediction_rows)
    write_csv(
        args.out_dir / "feature_group_metrics.csv",
        grouped_metrics(test_records, predictions["feature_evidence_arbitration"], "feature_type"),
    )
    write_csv(
        args.out_dir / "semantic_group_metrics.csv",
        grouped_metrics(test_records, predictions["feature_evidence_arbitration"], "defect_semantic"),
    )
    confusion = []
    for name, routes in predictions.items():
        confusion.extend(confusion_rows(test_records, routes, name))
    write_csv(args.out_dir / "confusion_by_method.csv", confusion)

    config = {
        "semantic_pairs": str(args.semantic_pairs),
        "out_dir": str(args.out_dir),
        "split_mode": args.split_mode,
        "train_ratio": args.train_ratio,
        "holdout_categories": list(args.holdout_categories),
        "holdout_features": list(args.holdout_features),
        "seed": args.seed,
        "alpha": args.alpha,
    }
    summary = {
        "config": config,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "train_rows": len(train_records),
        "test_rows": len(test_records),
        "route_counts_train": route_counts(train_records),
        "route_counts_test": route_counts(test_records),
        "feature_counts_train": dict(Counter(record.feature_type for record in train_records)),
        "feature_counts_test": dict(Counter(record.feature_type for record in test_records)),
        "feature_source_counts": feature_source_counts(records),
        "tuned_evidence_weight": model.evidence_weight,
        "methods": methods,
    }
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(
        args.out_dir / "report.md",
        config=config,
        train_records=train_records,
        test_records=test_records,
        methods=methods,
        feature_sources=feature_source_counts(records),
        tuned_weight=model.evidence_weight,
    )

    print(f"Train rows: {len(train_records)}")
    print(f"Test rows: {len(test_records)}")
    print(f"Report: {(args.out_dir / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
