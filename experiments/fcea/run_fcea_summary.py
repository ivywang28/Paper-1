from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fcea_router import FeatureConditionedEvidenceArbitrator, entropy_penalty


ROUTES = ["rgb", "geometry", "shared"]
ROUTE_TO_ID = {name: idx for idx, name in enumerate(ROUTES)}


@dataclass
class RunConfig:
    semantic_pairs: str
    out_dir: str
    seed: int
    split_mode: str
    train_ratio: float
    holdout_categories: list[str]
    context_field: str
    epochs: int
    batch_size: int
    lr: float
    hidden_dim: int
    dropout: float
    entropy_weight: float
    use_cuda: bool


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_float(row: dict, key: str) -> float | None:
    try:
        value = float(row[key])
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return value


def infer_semantic(row: dict) -> str:
    return row.get("defect_semantic_type") or row.get("defect_semantic") or "unknown"


def infer_context(row: dict, context_field: str) -> str:
    if context_field == "none":
        return ""
    return str(row.get(context_field, "") or "")


def route_from_semantic(semantic: str) -> str:
    if semantic == "appearance":
        return "rgb"
    if semantic == "geometry":
        return "geometry"
    if semantic == "mixed":
        return "shared"
    return "shared"


def route_from_scores(row: dict, margin: float = 0.25) -> str:
    rgb = float(row["rgb_score"])
    geo = float(row["depth_score"])
    if rgb >= geo + margin:
        return "rgb"
    if geo >= rgb + margin:
        return "geometry"
    return "shared"


def oracle_route(row: dict) -> str:
    values = [
        float(row["rgb_patch_auroc"]),
        float(row["depth_patch_auroc"]),
        float(row["fusion_patch_auroc"]),
    ]
    return ROUTES[int(np.argmax(values))]


def filter_rows(rows: list[dict]) -> list[dict]:
    keep: list[dict] = []
    needed = [
        "rgb_score",
        "depth_score",
        "rgb_patch_auroc",
        "depth_patch_auroc",
        "fusion_patch_auroc",
    ]
    for row in rows:
        if all(safe_float(row, key) is not None for key in needed):
            keep.append(row)
    return keep


def split_rows(
    rows: list[dict],
    split_mode: str,
    train_ratio: float,
    holdout_categories: list[str],
    seed: int,
) -> tuple[list[dict], list[dict]]:
    if split_mode == "category_holdout":
        holdout = set(holdout_categories)
        if not holdout:
            categories = sorted({str(row.get("object_class", row.get("part_id", ""))) for row in rows})
            holdout = set(categories[-max(1, len(categories) // 5):])
        train = [row for row in rows if str(row.get("object_class", row.get("part_id", ""))) not in holdout]
        test = [row for row in rows if str(row.get("object_class", row.get("part_id", ""))) in holdout]
        return train, test

    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    cut = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_ratio))))
    return shuffled[:cut], shuffled[cut:]


def vocab_from_rows(rows: list[dict], key_fn) -> list[str]:
    values = sorted({key_fn(row) for row in rows if key_fn(row)})
    return values


def one_hot(value: str, vocab: list[str]) -> list[float]:
    return [1.0 if value == item else 0.0 for item in vocab]


def numeric_features(row: dict) -> list[float]:
    rgb = float(row["rgb_score"])
    geo = float(row["depth_score"])
    shared = (rgb + geo) / 2.0
    conflict = abs(rgb - geo)
    total = rgb + geo + 1e-6
    rgb_rel = rgb / total
    geo_rel = geo / total
    return [
        np.log1p(max(rgb, 0.0)),
        np.log1p(max(geo, 0.0)),
        np.log1p(max(shared, 0.0)),
        rgb - geo,
        conflict,
        rgb_rel,
        geo_rel,
    ]


def build_matrix(
    rows: list[dict],
    semantic_vocab: list[str],
    context_vocab: list[str],
    context_field: str,
    include_semantic: bool,
    include_context: bool,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    numeric = np.asarray([numeric_features(row) for row in rows], dtype=np.float32)
    if mean is None:
        mean = numeric.mean(axis=0)
    if std is None:
        std = numeric.std(axis=0)
        std[std < 1e-6] = 1.0
    numeric = (numeric - mean) / std

    feature_rows: list[list[float]] = []
    targets: list[int] = []
    evidence: list[list[float]] = []
    sample_ids: list[str] = []
    for idx, row in enumerate(rows):
        feats = numeric[idx].tolist()
        if include_semantic:
            feats.extend(one_hot(infer_semantic(row), semantic_vocab))
        if include_context:
            feats.extend(one_hot(infer_context(row, context_field), context_vocab))
        feature_rows.append(feats)
        targets.append(ROUTE_TO_ID[oracle_route(row)])
        evidence.append(
            [
                float(row["rgb_patch_auroc"]),
                float(row["depth_patch_auroc"]),
                float(row["fusion_patch_auroc"]),
            ]
        )
        sample_ids.append(row.get("sample_id", f"row_{idx}"))
    return (
        np.asarray(feature_rows, dtype=np.float32),
        np.asarray(targets, dtype=np.int64),
        np.asarray(evidence, dtype=np.float32),
        sample_ids,
        mean,
        std,
    )


def train_router(
    x_train: np.ndarray,
    y_train: np.ndarray,
    ev_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ev_test: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[FeatureConditionedEvidenceArbitrator, dict]:
    model = FeatureConditionedEvidenceArbitrator(
        input_dim=x_train.shape[1],
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
        torch.from_numpy(ev_train),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        losses: list[float] = []
        for xb, yb, eb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            eb = eb.to(device)
            out = model(xb, eb)
            loss = criterion(out["logits"], yb)
            if args.entropy_weight:
                loss = loss - args.entropy_weight * entropy_penalty(out["weights"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 0 or epoch == args.epochs - 1 or (epoch + 1) % max(1, args.epochs // 5) == 0:
            metrics = evaluate_model(model, x_test, y_test, ev_test, device)
            metrics["epoch"] = epoch + 1
            metrics["train_loss"] = float(np.mean(losses)) if losses else 0.0
            history.append(metrics)
    return model, {"history": history}


def evaluate_model(
    model: FeatureConditionedEvidenceArbitrator,
    x: np.ndarray,
    y: np.ndarray,
    evidence: np.ndarray,
    device: torch.device,
) -> dict:
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x).to(device)
        eb = torch.from_numpy(evidence).to(device)
        out = model(xb, eb)
        weights = out["weights"].cpu().numpy()
    pred = weights.argmax(axis=1)
    selected = (weights * evidence).sum(axis=1)
    oracle = evidence.max(axis=1)
    return {
        "route_accuracy": float(accuracy_score(y, pred)),
        "route_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mean_selected_pauroc": float(selected.mean()),
        "mean_oracle_pauroc": float(oracle.mean()),
        "mean_regret": float((oracle - selected).mean()),
    }


def fixed_route_metrics(rows: list[dict], route_fn) -> dict:
    evidence = np.asarray(
        [
            [
                float(row["rgb_patch_auroc"]),
                float(row["depth_patch_auroc"]),
                float(row["fusion_patch_auroc"]),
            ]
            for row in rows
        ],
        dtype=np.float32,
    )
    y = np.asarray([ROUTE_TO_ID[oracle_route(row)] for row in rows], dtype=np.int64)
    pred = np.asarray([ROUTE_TO_ID[route_fn(row)] for row in rows], dtype=np.int64)
    selected = evidence[np.arange(len(rows)), pred]
    oracle = evidence.max(axis=1)
    return {
        "route_accuracy": float(accuracy_score(y, pred)),
        "route_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mean_selected_pauroc": float(selected.mean()),
        "mean_oracle_pauroc": float(oracle.mean()),
        "mean_regret": float((oracle - selected).mean()),
    }


def single_route_metrics(rows: list[dict], route: str) -> dict:
    return fixed_route_metrics(rows, lambda _row: route)


def learned_predictions(
    model: FeatureConditionedEvidenceArbitrator,
    x: np.ndarray,
    evidence: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x).to(device), torch.from_numpy(evidence).to(device))
    weights = out["weights"].cpu().numpy()
    return weights.argmax(axis=1), weights


def group_metrics(rows: list[dict], pred_routes: list[str]) -> dict[str, dict]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[infer_semantic(row)].append(idx)
    result = {}
    for group, indices in grouped.items():
        sub_rows = [rows[i] for i in indices]
        sub_pred = [pred_routes[i] for i in indices]
        evidence = np.asarray(
            [
                [
                    float(row["rgb_patch_auroc"]),
                    float(row["depth_patch_auroc"]),
                    float(row["fusion_patch_auroc"]),
                ]
                for row in sub_rows
            ],
            dtype=np.float32,
        )
        y = np.asarray([ROUTE_TO_ID[oracle_route(row)] for row in sub_rows], dtype=np.int64)
        pred = np.asarray([ROUTE_TO_ID[route] for route in sub_pred], dtype=np.int64)
        selected = evidence[np.arange(len(sub_rows)), pred]
        oracle = evidence.max(axis=1)
        result[group] = {
            "n": len(sub_rows),
            "route_accuracy": float(accuracy_score(y, pred)),
            "mean_selected_pauroc": float(selected.mean()),
            "mean_oracle_pauroc": float(oracle.mean()),
            "mean_regret": float((oracle - selected).mean()),
        }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(metrics: dict, config: RunConfig, train_n: int, test_n: int, route_counts: dict) -> str:
    lines = [
        "# FCEA Summary Experiment",
        "",
        "This smoke experiment tests whether modality arbitration can be learned from summary evidence fields.",
        "It is not yet a full pixel-level FCEA model; it validates the route-selection path before deeper integration.",
        "",
        "## Data",
        "",
        f"- Train rows: {train_n}",
        f"- Test rows: {test_n}",
        f"- Split mode: {config.split_mode}",
        f"- Context field: {config.context_field}",
        "",
        "## Route Distribution",
        "",
        "| Route | Count |",
        "|---|---:|",
    ]
    for route, count in sorted(route_counts.items()):
        lines.append(f"| {route} | {count} |")
    lines.extend(["", "## Metrics", "", "| Method | Route Acc | Bal Acc | Selected P-AUROC | Oracle P-AUROC | Regret |", "|---|---:|---:|---:|---:|---:|"])
    for method, vals in metrics["methods"].items():
        lines.append(
            f"| {method} | {vals['route_accuracy']:.4f} | {vals['route_balanced_accuracy']:.4f} | "
            f"{vals['mean_selected_pauroc']:.4f} | {vals['mean_oracle_pauroc']:.4f} | {vals['mean_regret']:.4f} |"
        )
    lines.extend(["", "## Group Metrics: FCEA Full", ""])
    lines.extend(["| Group | N | Route Acc | Selected P-AUROC | Oracle P-AUROC | Regret |", "|---|---:|---:|---:|---:|---:|"])
    for group, vals in metrics["groups_fcea_full"].items():
        lines.append(
            f"| {group} | {vals['n']} | {vals['route_accuracy']:.4f} | {vals['mean_selected_pauroc']:.4f} | "
            f"{vals['mean_oracle_pauroc']:.4f} | {vals['mean_regret']:.4f} |"
        )
    lines.extend(["", "## Caveat", ""])
    lines.append(
        "The supervision target here is the oracle-best route computed from patch AUROC, so this is a feasibility and ablation scaffold, not a final deployable training protocol."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a minimal FCEA route-selection experiment on semantic-pair summaries.")
    parser.add_argument("--semantic-pairs", type=Path, default=Path("outputs/semantic_pair_minival/semantic_pairs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/fcea_summary_smoke"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-mode", choices=["random", "category_holdout"], default="random")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--holdout-categories", nargs="*", default=[])
    parser.add_argument("--context-field", default="object_class", help="Use 'none' to disable context one-hot.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--entropy-weight", type=float, default=0.0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = filter_rows(read_jsonl(args.semantic_pairs))
    if len(rows) < 4:
        raise ValueError("Need at least 4 valid semantic-pair rows for this experiment.")
    train_rows, test_rows = split_rows(
        rows,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        holdout_categories=args.holdout_categories,
        seed=args.seed,
    )
    if not train_rows or not test_rows:
        raise ValueError("Train/test split produced an empty split.")

    semantic_vocab = vocab_from_rows(train_rows, infer_semantic)
    context_vocab = vocab_from_rows(train_rows, lambda row: infer_context(row, args.context_field))

    x_train_full, y_train, ev_train, _, mean, std = build_matrix(
        train_rows,
        semantic_vocab,
        context_vocab,
        args.context_field,
        include_semantic=True,
        include_context=args.context_field != "none",
    )
    x_test_full, y_test, ev_test, test_ids, _, _ = build_matrix(
        test_rows,
        semantic_vocab,
        context_vocab,
        args.context_field,
        include_semantic=True,
        include_context=args.context_field != "none",
        mean=mean,
        std=std,
    )
    x_train_no_sem, _, _, _, mean_no_sem, std_no_sem = build_matrix(
        train_rows,
        semantic_vocab,
        context_vocab,
        args.context_field,
        include_semantic=False,
        include_context=args.context_field != "none",
    )
    x_test_no_sem, _, _, _, _, _ = build_matrix(
        test_rows,
        semantic_vocab,
        context_vocab,
        args.context_field,
        include_semantic=False,
        include_context=args.context_field != "none",
        mean=mean_no_sem,
        std=std_no_sem,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    full_model, full_info = train_router(x_train_full, y_train, ev_train, x_test_full, y_test, ev_test, args, device)
    no_sem_model, no_sem_info = train_router(x_train_no_sem, y_train, ev_train, x_test_no_sem, y_test, ev_test, args, device)

    pred_full, weights_full = learned_predictions(full_model, x_test_full, ev_test, device)
    pred_no_sem, weights_no_sem = learned_predictions(no_sem_model, x_test_no_sem, ev_test, device)
    full_routes = [ROUTES[int(idx)] for idx in pred_full]
    no_sem_routes = [ROUTES[int(idx)] for idx in pred_no_sem]

    methods = {
        "rgb_only": single_route_metrics(test_rows, "rgb"),
        "geometry_only": single_route_metrics(test_rows, "geometry"),
        "shared_fusion_only": single_route_metrics(test_rows, "shared"),
        "semantic_prior": fixed_route_metrics(test_rows, lambda row: route_from_semantic(infer_semantic(row))),
        "evidence_dominant": fixed_route_metrics(test_rows, route_from_scores),
        "fcea_no_semantic": evaluate_model(no_sem_model, x_test_no_sem, y_test, ev_test, device),
        "fcea_full": evaluate_model(full_model, x_test_full, y_test, ev_test, device),
    }
    metrics = {
        "methods": methods,
        "groups_fcea_full": group_metrics(test_rows, full_routes),
        "train_history_full": full_info["history"],
        "train_history_no_semantic": no_sem_info["history"],
    }

    prediction_rows: list[dict] = []
    for i, row in enumerate(test_rows):
        prediction_rows.append(
            {
                "sample_id": test_ids[i],
                "object_class": row.get("object_class", ""),
                "defect_label": row.get("defect_label", ""),
                "defect_semantic_type": infer_semantic(row),
                "oracle_route": oracle_route(row),
                "semantic_prior_route": route_from_semantic(infer_semantic(row)),
                "evidence_dominant_route": route_from_scores(row),
                "fcea_no_semantic_route": no_sem_routes[i],
                "fcea_full_route": full_routes[i],
                "w_rgb": f"{weights_full[i, 0]:.6f}",
                "w_geometry": f"{weights_full[i, 1]:.6f}",
                "w_shared": f"{weights_full[i, 2]:.6f}",
                "rgb_patch_auroc": f"{float(row['rgb_patch_auroc']):.6f}",
                "depth_patch_auroc": f"{float(row['depth_patch_auroc']):.6f}",
                "fusion_patch_auroc": f"{float(row['fusion_patch_auroc']):.6f}",
                "rgb_score": f"{float(row['rgb_score']):.6f}",
                "depth_score": f"{float(row['depth_score']):.6f}",
            }
        )

    config = RunConfig(
        semantic_pairs=str(args.semantic_pairs),
        out_dir=str(args.out_dir),
        seed=args.seed,
        split_mode=args.split_mode,
        train_ratio=args.train_ratio,
        holdout_categories=list(args.holdout_categories),
        context_field=args.context_field,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        entropy_weight=args.entropy_weight,
        use_cuda=device.type == "cuda",
    )
    run_info = {
        "config": asdict(config),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "route_counts_train": dict(Counter(oracle_route(row) for row in train_rows)),
        "route_counts_test": dict(Counter(oracle_route(row) for row in test_rows)),
        "semantic_vocab": semantic_vocab,
        "context_vocab": context_vocab,
    }

    (args.out_dir / "metrics_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    write_csv(
        args.out_dir / "metrics_table.csv",
        [{"method": name, **vals} for name, vals in methods.items()],
    )
    write_csv(args.out_dir / "route_predictions.csv", prediction_rows)
    (args.out_dir / "report.md").write_text(
        markdown_report(metrics, config, len(train_rows), len(test_rows), run_info["route_counts_test"]),
        encoding="utf-8",
    )
    torch.save(
        {
            "model_state": full_model.state_dict(),
            "semantic_vocab": semantic_vocab,
            "context_vocab": context_vocab,
            "mean": mean,
            "std": std,
            "config": asdict(config),
        },
        args.out_dir / "fcea_full.pt",
    )

    print(f"Train rows: {len(train_rows)}")
    print(f"Test rows: {len(test_rows)}")
    print(f"Device: {device}")
    print(f"Report: {(args.out_dir / 'report.md').resolve()}")
    print(f"Metrics: {(args.out_dir / 'metrics_table.csv').resolve()}")


if __name__ == "__main__":
    main()
