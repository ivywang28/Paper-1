from __future__ import annotations

from dataclasses import dataclass

import numpy as np


EPS = 1e-12


class AUPROError(ValueError):
    """Raised when AUPRO is not defined for the supplied masks."""


@dataclass(frozen=True)
class AUPROCurve:
    fpr: np.ndarray
    pro: np.ndarray
    thresholds: np.ndarray
    n_regions: int
    n_normal_pixels: int


def compute_aupro(
    scores: np.ndarray,
    gt_masks: np.ndarray,
    valid_masks: np.ndarray | None = None,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    curve = compute_aupro_curve(scores, gt_masks, valid_masks, max_fpr=max_fpr, num_thresholds=num_thresholds)
    return normalized_auc(curve.fpr, curve.pro, max_fpr)


def compute_aupro_curve(
    scores: np.ndarray,
    gt_masks: np.ndarray,
    valid_masks: np.ndarray | None = None,
    max_fpr: float = 0.30,
    num_thresholds: int = 200,
) -> AUPROCurve:
    score_arr, gt_arr, valid_arr = normalize_inputs(scores, gt_masks, valid_masks)
    regions: list[np.ndarray] = []
    normal_count = 0
    valid_scores = []
    for idx in range(score_arr.shape[0]):
        valid = valid_arr[idx] & np.isfinite(score_arr[idx])
        gt = (gt_arr[idx] > 0) & valid
        for component in connected_components(gt):
            image_col = np.full((component.shape[0], 1), idx, dtype=np.int64)
            regions.append(np.concatenate([image_col, component], axis=1))
        normal = valid & ~gt
        normal_count += int(normal.sum())
        valid_scores.append(score_arr[idx][valid])
    if not regions:
        raise AUPROError("AUPRO is undefined: no valid anomaly regions in GT masks.")
    if normal_count == 0:
        raise AUPROError("AUPRO is undefined: no valid normal pixels for FPR.")

    values = np.concatenate(valid_scores) if valid_scores else np.asarray([], dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise AUPROError("AUPRO is undefined: no finite anomaly scores.")
    thresholds = threshold_grid(values, num_thresholds)

    fprs = []
    pros = []
    for threshold in thresholds:
        fp = 0
        pro_values = []
        for idx in range(score_arr.shape[0]):
            valid = valid_arr[idx] & np.isfinite(score_arr[idx])
            pred = (score_arr[idx] >= threshold) & valid
            gt = (gt_arr[idx] > 0) & valid
            fp += int((pred & ~gt).sum())
        for region in regions:
            image_idx = int(region[0, 0])
            yy = region[:, 1]
            xx = region[:, 2]
            pred_region = score_arr[image_idx, yy, xx] >= threshold
            pro_values.append(float(pred_region.mean()))
        fprs.append(fp / max(normal_count, 1))
        pros.append(float(np.mean(pro_values)))

    fpr, pro, thresholds = prepare_curve(np.asarray(fprs, dtype=np.float32), np.asarray(pros, dtype=np.float32), thresholds, max_fpr)
    return AUPROCurve(fpr=fpr, pro=pro, thresholds=thresholds, n_regions=len(regions), n_normal_pixels=normal_count)


def normalize_inputs(
    scores: np.ndarray,
    gt_masks: np.ndarray,
    valid_masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score_arr = np.asarray(scores, dtype=np.float32)
    gt_arr = np.asarray(gt_masks)
    if score_arr.ndim == 2:
        score_arr = score_arr[None, ...]
    if gt_arr.ndim == 2:
        gt_arr = gt_arr[None, ...]
    if score_arr.ndim != 3 or gt_arr.ndim != 3 or score_arr.shape != gt_arr.shape:
        raise AUPROError(f"scores and gt_masks must be [N,H,W] with same shape, got {score_arr.shape} and {gt_arr.shape}")
    if valid_masks is None:
        valid_arr = np.ones(score_arr.shape, dtype=bool)
    else:
        valid_arr = np.asarray(valid_masks, dtype=bool)
        if valid_arr.ndim == 2:
            valid_arr = valid_arr[None, ...]
        if valid_arr.shape != score_arr.shape:
            raise AUPROError(f"valid_masks must match scores shape, got {valid_arr.shape} and {score_arr.shape}")
    return score_arr, gt_arr, valid_arr


def threshold_grid(values: np.ndarray, num_thresholds: int) -> np.ndarray:
    hi = float(np.max(values))
    lo = float(np.min(values))
    if hi <= lo:
        return np.asarray([hi + EPS, hi, lo - EPS], dtype=np.float32)
    count = max(8, int(num_thresholds))
    return np.linspace(hi + EPS, lo - EPS, count, dtype=np.float32)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    arr = np.asarray(mask, dtype=bool)
    seen = np.zeros(arr.shape, dtype=bool)
    comps: list[np.ndarray] = []
    for y in range(arr.shape[0]):
        for x in range(arr.shape[1]):
            if not arr[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            coords = []
            while stack:
                cy, cx = stack.pop()
                coords.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < arr.shape[0] and 0 <= nx < arr.shape[1] and arr[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            comps.append(np.asarray(coords, dtype=np.int64))
    return comps


def prepare_curve(
    fpr: np.ndarray,
    pro: np.ndarray,
    thresholds: np.ndarray,
    max_fpr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(fpr, kind="mergesort")
    fpr = fpr[order]
    pro = pro[order]
    thresholds = thresholds[order]
    uniq_fpr = []
    uniq_pro = []
    uniq_thr = []
    for value in np.unique(fpr):
        mask = fpr == value
        uniq_fpr.append(float(value))
        uniq_pro.append(float(np.max(pro[mask])))
        uniq_thr.append(float(thresholds[mask][np.argmax(pro[mask])]))
    fpr = np.asarray(uniq_fpr, dtype=np.float32)
    pro = np.asarray(uniq_pro, dtype=np.float32)
    thresholds = np.asarray(uniq_thr, dtype=np.float32)
    if fpr[0] > 0.0:
        fpr = np.insert(fpr, 0, 0.0)
        pro = np.insert(pro, 0, pro[0])
        thresholds = np.insert(thresholds, 0, thresholds[0])
    if fpr[-1] < max_fpr:
        fpr = np.append(fpr, max_fpr)
        pro = np.append(pro, pro[-1])
        thresholds = np.append(thresholds, thresholds[-1])
    elif not np.any(np.isclose(fpr, max_fpr)):
        pro_at = np.interp(max_fpr, fpr, pro)
        fpr = np.append(fpr, max_fpr)
        pro = np.append(pro, pro_at)
        thresholds = np.append(thresholds, thresholds[-1])
        order = np.argsort(fpr, kind="mergesort")
        fpr, pro, thresholds = fpr[order], pro[order], thresholds[order]
    keep = fpr <= max_fpr + 1e-8
    return fpr[keep], pro[keep], thresholds[keep]


def normalized_auc(fpr: np.ndarray, pro: np.ndarray, max_fpr: float) -> float:
    if fpr.size < 2:
        raise AUPROError("AUPRO is undefined: not enough curve points.")
    return float(np.trapz(pro, fpr) / max(max_fpr, EPS))
