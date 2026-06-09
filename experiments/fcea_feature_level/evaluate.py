from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

from dataset import FeatureRecord, ROUTE_TO_ID, ROUTES


def route_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for route_idx in range(len(ROUTES)):
        mask = y_true == route_idx
        if not mask.any():
            continue
        recalls.append(float((y_pred[mask] == route_idx).mean()))
    if not recalls:
        return float("nan")
    return float(np.mean(recalls))


def route_metrics(records: list[FeatureRecord], pred_routes: list[str]) -> dict[str, float]:
    if not records:
        return {
            "route_accuracy": float("nan"),
            "route_balanced_accuracy": float("nan"),
            "mean_selected_pauroc": float("nan"),
            "mean_oracle_pauroc": float("nan"),
            "mean_regret": float("nan"),
            "structure_overtrust_rate": float("nan"),
            "structure_subset_regret": float("nan"),
        }

    y = np.asarray([ROUTE_TO_ID[record.oracle_route] for record in records], dtype=np.int64)
    pred = np.asarray([ROUTE_TO_ID[route] for route in pred_routes], dtype=np.int64)
    quality = np.asarray([record.quality_scores for record in records], dtype=np.float32)
    selected = quality[np.arange(len(records)), pred]
    oracle = quality.max(axis=1)

    structure_indices = [
        idx
        for idx, record in enumerate(records)
        if record.structure_sensitive
    ]
    overtrust_indices = [
        idx
        for idx in structure_indices
        if pred_routes[idx] == "geometry" and records[idx].oracle_route != "geometry"
    ]
    structure_regret = (
        float((oracle[structure_indices] - selected[structure_indices]).mean())
        if structure_indices
        else float("nan")
    )

    return {
        "route_accuracy": float(accuracy_score(y, pred)),
        "route_balanced_accuracy": route_balanced_accuracy(y, pred),
        "mean_selected_pauroc": float(selected.mean()),
        "mean_oracle_pauroc": float(oracle.mean()),
        "mean_regret": float((oracle - selected).mean()),
        # Proxy for normal-structure false positives until pixel-level normal
        # structure masks are available.
        "structure_overtrust_rate": float(len(overtrust_indices) / max(1, len(structure_indices))),
        "structure_subset_regret": structure_regret,
    }


def grouped_metrics(records: list[FeatureRecord], pred_routes: list[str], group_key: str) -> list[dict]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, record in enumerate(records):
        value = getattr(record, group_key)
        groups[str(value)].append(idx)

    rows = []
    for value, indices in sorted(groups.items()):
        sub_records = [records[idx] for idx in indices]
        sub_pred = [pred_routes[idx] for idx in indices]
        rows.append({"group": value, "n": len(indices), **route_metrics(sub_records, sub_pred)})
    return rows


def confusion_rows(records: list[FeatureRecord], pred_routes: list[str], method: str) -> list[dict]:
    rows = []
    for oracle in ROUTES:
        row = {"method": method, "oracle_route": oracle}
        for pred in ROUTES:
            row[f"pred_{pred}"] = sum(
                1 for record, route in zip(records, pred_routes)
                if record.oracle_route == oracle and route == pred
            )
        rows.append(row)
    return rows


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
