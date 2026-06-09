from __future__ import annotations

"""
Self-supervised geometry losses for P-LSRE local surface tokens.

These helpers operate only on normal-support geometry packets. They return
diagnostic scalar losses used in reports and ablations; no test GT is consumed.
"""

import numpy as np


EPS = 1e-6


def masked_local_point_reconstruction_loss(
    target_points: np.ndarray,
    reconstructed_points: np.ndarray,
    local_valid: np.ndarray,
    normal_loss_weight: float = 0.1,
) -> float:
    target = np.asarray(target_points, dtype=np.float32)
    recon = np.asarray(reconstructed_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    if target.shape != recon.shape or target.shape[:-1] != valid.shape:
        raise ValueError("target_points, reconstructed_points, and local_valid shapes are inconsistent.")
    diff = (target - recon) ** 2
    weights = np.ones((target.shape[-1],), dtype=np.float32)
    normal_idx = infer_normal_indices(target.shape[-1])
    if normal_idx:
        weights[normal_idx] = float(normal_loss_weight)
    vals = diff[valid] * weights[None, :]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def augmentation_consistency_loss(z_a: np.ndarray, z_b: np.ndarray, patch_valid: np.ndarray | None = None) -> float:
    a = np.asarray(z_a, dtype=np.float32)
    b = np.asarray(z_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"z_a and z_b must share shape, got {a.shape} and {b.shape}")
    valid = np.ones(a.shape[:-1], dtype=bool) if patch_valid is None else np.asarray(patch_valid, dtype=bool)
    vals = ((a - b) ** 2)[valid]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))


def local_compactness_loss(z_geo: np.ndarray, patch_valid: np.ndarray | None = None) -> float:
    z = np.asarray(z_geo, dtype=np.float32)
    if z.ndim == 4:
        z = z.reshape(z.shape[0], z.shape[1] * z.shape[2], z.shape[3])
        valid = np.ones(z.shape[:2], dtype=bool) if patch_valid is None else np.asarray(patch_valid, dtype=bool).reshape(z.shape[:2])
    elif z.ndim == 3:
        valid = np.ones(z.shape[:2], dtype=bool) if patch_valid is None else np.asarray(patch_valid, dtype=bool)
    else:
        raise ValueError(f"z_geo must be [N,H,W,D] or [N,P,D], got {z_geo.shape}")
    vals = []
    for pos in range(z.shape[1]):
        mask = valid[:, pos]
        if int(mask.sum()) > 1:
            vals.append(float(np.mean(np.var(z[mask, pos], axis=0))))
    return float(np.mean(vals)) if vals else float("nan")


def point_to_plane_auxiliary_loss(local_points: np.ndarray, local_valid: np.ndarray, plane_channel: int | None = None) -> float:
    points = np.asarray(local_points, dtype=np.float32)
    valid = np.asarray(local_valid, dtype=bool)
    if plane_channel is None:
        plane_channel = points.shape[-1] - 1
    if plane_channel < 0 or plane_channel >= points.shape[-1]:
        raise ValueError(f"plane_channel {plane_channel} is out of bounds for {points.shape[-1]} channels")
    vals = np.abs(points[..., plane_channel])[valid]
    return float(np.mean(vals)) if vals.size else float("nan")


def infer_normal_indices(dim: int) -> list[int]:
    if dim >= 14:
        return [10, 11, 12]
    if dim >= 11:
        return [7, 8, 9]
    if dim >= 9:
        return [5, 6, 7]
    return []
