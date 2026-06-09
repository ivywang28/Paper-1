from __future__ import annotations

"""
Candidate relation-token builders for FG-TREM H_cross.

These tokenizers consume aligned RGB and Geo feature tokens. They never consume
H_rgb/H_geo heatmaps, GT masks, or anomaly labels.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from modules.correspondence_projector import (
    CorrespondenceProjector,
    CorrespondenceProjectorConfig,
    l2_normalize,
    pca_basis,
    position_encoding,
    robust_standardize_fit,
    ridge_solve,
)
from modules.cross_pair_sampler import sample_cross_pairs


@dataclass(frozen=True)
class CrossTokenizerCandidate:
    name: str
    candidate: str = "relation_mlp"
    relation_dim: int = 24
    seed: int = 0
    use_bidirectional_prediction: bool = True
    use_marginal_suppression: bool = True
    use_position_encoding: bool = True
    text_anchor_enabled: bool = False


@dataclass
class FittedCrossRelationTokenizer:
    candidate: CrossTokenizerCandidate
    projector: Any
    grid: int
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        support_rgb: np.ndarray,
        support_geo: np.ndarray,
        support_valid: np.ndarray,
        candidate: CrossTokenizerCandidate,
    ) -> "FittedCrossRelationTokenizer":
        rgb, geo, valid, grid = flatten_grid_tokens(support_rgb, support_geo, support_valid)
        if candidate.candidate.startswith("crt_lite"):
            projector = CRTLITEProjector.fit(rgb, geo, valid, grid, candidate)
            diagnostics = dict(projector.diagnostics)
            diagnostics["text_anchor_enabled"] = bool(candidate.text_anchor_enabled)
            return cls(candidate, projector, grid, diagnostics)
        pairs = sample_cross_pairs(rgb, geo, valid, grid=grid, seed=candidate.seed)
        cfg = CorrespondenceProjectorConfig(
            relation_dim=candidate.relation_dim,
            seed=candidate.seed,
            use_bidirectional_prediction=candidate.use_bidirectional_prediction,
            use_marginal_suppression=candidate.use_marginal_suppression,
            use_position_encoding=candidate.use_position_encoding,
        )
        projector = CorrespondenceProjector.fit(pairs, rgb, geo, grid=grid, config=cfg)
        diagnostics = {
            "c2_real_enabled": False,
            "forward_path": "relation_mlp_correspondence_projector",
            "tokenizer": "relation_mlp",
            "projector": "CorrespondenceProjector",
            **projector.diagnostics,
        }
        return cls(candidate, projector, grid, diagnostics)

    def transform(self, rgb_tokens: np.ndarray, geo_tokens: np.ndarray) -> np.ndarray:
        rgb, geo, _valid, grid = flatten_grid_tokens(rgb_tokens, geo_tokens, None, expected_grid=self.grid)
        rows = [self.projector.transform(rgb[idx], geo[idx]).reshape(grid, grid, -1) for idx in range(rgb.shape[0])]
        return np.asarray(rows, dtype=np.float32)

    def diagnostic_projector_input(self, rgb_tokens: np.ndarray, geo_tokens: np.ndarray) -> np.ndarray:
        rgb, geo, _valid, _grid = flatten_grid_tokens(rgb_tokens, geo_tokens, None, expected_grid=self.grid)
        if hasattr(self.projector, "projector_input"):
            rows = [self.projector.projector_input(rgb[idx], geo[idx]) for idx in range(rgb.shape[0])]
            return np.asarray(rows, dtype=np.float32)
        rows = [np.concatenate([rgb[idx], geo[idx]], axis=1) for idx in range(rgb.shape[0])]
        return np.asarray(rows, dtype=np.float32)

    def diagnostic_transformer_output(self, rgb_tokens: np.ndarray, geo_tokens: np.ndarray) -> np.ndarray:
        return self.transform(rgb_tokens, geo_tokens)


@dataclass
class CRTLITEProjector:
    grid: int
    relation_dim: int
    rgb_mean: np.ndarray
    rgb_std: np.ndarray
    geo_mean: np.ndarray
    geo_std: np.ndarray
    rgb_basis: np.ndarray
    geo_basis: np.ndarray
    cross_mean: np.ndarray
    cross_std: np.ndarray
    feature_basis: np.ndarray
    rgb_to_geo: np.ndarray
    geo_to_rgb: np.ndarray
    feature_mode: str
    token_normalization: str
    output_normalization: str
    diagnostics: dict[str, Any]

    @classmethod
    def fit(
        cls,
        support_rgb: np.ndarray,
        support_geo: np.ndarray,
        support_valid: np.ndarray,
        grid: int,
        candidate: CrossTokenizerCandidate,
    ) -> "CRTLITEProjector":
        rgb = np.asarray(support_rgb, dtype=np.float32).reshape(-1, support_rgb.shape[-1])
        geo = np.asarray(support_geo, dtype=np.float32).reshape(-1, support_geo.shape[-1])
        valid = np.asarray(support_valid, dtype=bool).reshape(-1)
        fit_mask = valid & np.all(np.isfinite(rgb), axis=1) & np.all(np.isfinite(geo), axis=1)
        if int(fit_mask.sum()) < 2:
            fit_mask = np.ones(rgb.shape[0], dtype=bool)
        rgb_fit = rgb[fit_mask]
        geo_fit = geo[fit_mask]
        rgb_mean, rgb_std = robust_standardize_fit(rgb_fit)
        geo_mean, geo_std = robust_standardize_fit(geo_fit)
        dim = max(1, min(candidate.relation_dim, rgb_fit.shape[1], geo_fit.shape[1], max(1, int(fit_mask.sum()) - 1)))
        rgb_z = (rgb_fit - rgb_mean) / rgb_std
        geo_z = (geo_fit - geo_mean) / geo_std
        rgb_basis = pca_basis(rgb_z, dim)
        geo_basis = pca_basis(geo_z, dim)
        feature_mode = infer_crt_lite_feature_mode(candidate.candidate)
        token_normalization = "l2" if "l2_token_norm" in candidate.candidate else ("layernorm" if "layernorm_token" in candidate.candidate else "none")
        output_normalization = "layernorm" if "layernorm_output" in candidate.candidate or feature_mode == "v2" else "none"
        rgb_common, geo_common = project_common_tokens(rgb_z, geo_z, rgb_basis, geo_basis, token_normalization)
        rgb_to_geo = ridge_solve(add_bias(rgb_common), geo_common, 1e-3)
        geo_to_rgb = ridge_solve(add_bias(geo_common), rgb_common, 1e-3)
        pos = np.tile(np.arange(grid * grid, dtype=np.int64), max(1, support_rgb.shape[0]))[: rgb.shape[0]]
        cross_raw = crt_lite_cross_features(
            rgb,
            geo,
            pos,
            grid,
            rgb_mean,
            rgb_std,
            geo_mean,
            geo_std,
            rgb_basis,
            geo_basis,
            rgb_to_geo,
            geo_to_rgb,
            token_normalization,
            feature_mode,
        )[fit_mask]
        cross_mean, cross_std = robust_standardize_fit(cross_raw)
        cross_z = (cross_raw - cross_mean) / cross_std
        feature_basis = pca_basis(cross_z, dim)
        path = candidate.candidate if feature_mode.startswith("v2") else "crt_lite_cross_token_mlp_mixer"
        diagnostics = {
            "c2_real_enabled": True,
            "forward_path": path,
            "tokenizer": "crt_lite_cross_tokens",
            "projector": "CRTLITEProjector",
            "cross_token_input_dim": int(cross_raw.shape[1]),
            "relation_dim": int(feature_basis.shape[1]),
            "token_mixer": "local_neighbor_plus_global_context",
            "support_valid_tokens": int(fit_mask.sum()),
            "feature_mode": feature_mode,
            "token_normalization": token_normalization,
            "output_normalization": output_normalization,
        }
        return cls(
            grid=grid,
            relation_dim=int(feature_basis.shape[1]),
            rgb_mean=rgb_mean.astype(np.float32),
            rgb_std=rgb_std.astype(np.float32),
            geo_mean=geo_mean.astype(np.float32),
            geo_std=geo_std.astype(np.float32),
            rgb_basis=rgb_basis.astype(np.float32),
            geo_basis=geo_basis.astype(np.float32),
            cross_mean=cross_mean.astype(np.float32),
            cross_std=cross_std.astype(np.float32),
            feature_basis=feature_basis.astype(np.float32),
            rgb_to_geo=rgb_to_geo.astype(np.float32),
            geo_to_rgb=geo_to_rgb.astype(np.float32),
            feature_mode=feature_mode,
            token_normalization=token_normalization,
            output_normalization=output_normalization,
            diagnostics=diagnostics,
        )

    def projector_input(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        pos = np.arange(np.asarray(rgb).shape[0], dtype=np.int64)
        raw = crt_lite_cross_features(
            rgb,
            geo,
            pos,
            self.grid,
            self.rgb_mean,
            self.rgb_std,
            self.geo_mean,
            self.geo_std,
            self.rgb_basis,
            self.geo_basis,
            self.rgb_to_geo,
            self.geo_to_rgb,
            self.token_normalization,
            self.feature_mode,
        )
        return np.nan_to_num(((raw - self.cross_mean) / self.cross_std).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def transform(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        x = self.projector_input(rgb, geo)
        tokens = x @ self.feature_basis
        mixed = mlp_mixer_tokens(tokens, self.grid)
        if self.output_normalization == "layernorm":
            mixed = layernorm_rows(mixed)
        return np.nan_to_num(mixed.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def crt_lite_cross_features(
    rgb: np.ndarray,
    geo: np.ndarray,
    pos: np.ndarray,
    grid: int,
    rgb_mean: np.ndarray,
    rgb_std: np.ndarray,
    geo_mean: np.ndarray,
    geo_std: np.ndarray,
    rgb_basis: np.ndarray,
    geo_basis: np.ndarray,
    rgb_to_geo: np.ndarray,
    geo_to_rgb: np.ndarray,
    token_normalization: str = "none",
    feature_mode: str = "v1",
) -> np.ndarray:
    rgb_z = (np.asarray(rgb, dtype=np.float32) - rgb_mean) / rgb_std
    geo_z = (np.asarray(geo, dtype=np.float32) - geo_mean) / geo_std
    rgb_proj, geo_proj = project_common_tokens(rgb_z, geo_z, rgb_basis, geo_basis, token_normalization)
    rgb_norm = l2_normalize(rgb_proj)
    geo_norm = l2_normalize(geo_proj)
    cos = np.sum(rgb_norm * geo_norm, axis=1, keepdims=True)
    signed_diff = rgb_proj - geo_proj
    if feature_mode.startswith("v2"):
        pred_geo = add_bias(rgb_proj) @ rgb_to_geo
        pred_rgb = add_bias(geo_proj) @ geo_to_rgb
        local = local_neighborhood_correspondence_difference(signed_diff, grid)
        abs_rgb_residual = np.abs(rgb_proj - pred_rgb)
        abs_geo_residual = np.abs(pred_geo - geo_proj)
        abs_correspondence = np.abs(signed_diff)
        interaction = rgb_proj * pred_geo
        if feature_mode == "v2_abs_only":
            parts = [
                abs_rgb_residual,
                abs_geo_residual,
                abs_correspondence,
            ]
        elif feature_mode == "v2_no_neighbor":
            parts = [
                rgb_proj,
                geo_proj,
                abs_rgb_residual,
                abs_geo_residual,
                1.0 - cos,
                interaction,
                abs_correspondence,
                position_encoding(pos, grid),
            ]
        elif feature_mode == "v2_no_interaction":
            parts = [
                rgb_proj,
                geo_proj,
                abs_rgb_residual,
                abs_geo_residual,
                1.0 - cos,
                abs_correspondence,
                local,
                position_encoding(pos, grid),
            ]
        else:
            parts = [
                rgb_proj,
                geo_proj,
                abs_rgb_residual,
                abs_geo_residual,
                1.0 - cos,
                interaction,
                abs_correspondence,
                local,
                position_encoding(pos, grid),
            ]
    else:
        parts = [
            rgb_proj,
            geo_proj,
            signed_diff,
            np.abs(signed_diff),
            rgb_proj * geo_proj,
            cos,
            position_encoding(pos, grid),
        ]
    return np.nan_to_num(np.concatenate(parts, axis=1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def infer_crt_lite_feature_mode(candidate: str) -> str:
    if "correspondence_residual_v2_abs_only" in candidate:
        return "v2_abs_only"
    if "correspondence_residual_v2_no_neighbor" in candidate:
        return "v2_no_neighbor"
    if "correspondence_residual_v2_no_interaction" in candidate:
        return "v2_no_interaction"
    if "correspondence_residual_v2" in candidate:
        return "v2"
    return "v1"


def project_common_tokens(
    rgb_z: np.ndarray,
    geo_z: np.ndarray,
    rgb_basis: np.ndarray,
    geo_basis: np.ndarray,
    token_normalization: str = "none",
) -> tuple[np.ndarray, np.ndarray]:
    rgb_proj = np.asarray(rgb_z, dtype=np.float32) @ rgb_basis
    geo_proj = np.asarray(geo_z, dtype=np.float32) @ geo_basis
    dim = min(rgb_proj.shape[1], geo_proj.shape[1])
    rgb_proj = rgb_proj[:, :dim]
    geo_proj = geo_proj[:, :dim]
    if token_normalization == "l2":
        return l2_normalize(rgb_proj).astype(np.float32), l2_normalize(geo_proj).astype(np.float32)
    if token_normalization == "layernorm":
        return layernorm_rows(rgb_proj), layernorm_rows(geo_proj)
    return rgb_proj.astype(np.float32), geo_proj.astype(np.float32)


def add_bias(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return np.concatenate([arr, np.ones((arr.shape[0], 1), dtype=np.float32)], axis=1)


def layernorm_rows(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    return np.nan_to_num(((arr - mean) / np.maximum(std, 1e-6)).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def local_neighborhood_correspondence_difference(diff: np.ndarray, grid: int) -> np.ndarray:
    arr = np.asarray(diff, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != grid * grid:
        return np.zeros_like(arr)
    image = arr.reshape(grid, grid, arr.shape[1])
    neighbor_sum = np.zeros_like(image)
    counts = np.zeros((grid, grid, 1), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src_y0 = max(0, -dy)
        src_y1 = min(grid, grid - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(grid, grid - dx)
        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx
        neighbor_sum[dst_y0:dst_y1, dst_x0:dst_x1] += image[src_y0:src_y1, src_x0:src_x1]
        counts[dst_y0:dst_y1, dst_x0:dst_x1] += 1.0
    neighbor = neighbor_sum / np.maximum(counts, 1.0)
    return np.abs(image - neighbor).reshape(arr.shape).astype(np.float32)


def mlp_mixer_tokens(tokens: np.ndarray, grid: int) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != grid * grid:
        return np.tanh(arr)
    image = arr.reshape(grid, grid, arr.shape[1])
    neighbor_sum = np.zeros_like(image)
    counts = np.zeros((grid, grid, 1), dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src_y0 = max(0, -dy)
        src_y1 = min(grid, grid - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(grid, grid - dx)
        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx
        neighbor_sum[dst_y0:dst_y1, dst_x0:dst_x1] += image[src_y0:src_y1, src_x0:src_x1]
        counts[dst_y0:dst_y1, dst_x0:dst_x1] += 1.0
    neighbor = neighbor_sum / np.maximum(counts, 1.0)
    global_context = image.mean(axis=(0, 1), keepdims=True)
    mixed = 0.70 * image + 0.20 * neighbor + 0.10 * global_context
    return np.tanh(mixed.reshape(arr.shape)).astype(np.float32)


class CrossRelationTokenizerPool:
    def __init__(self, candidates: list[CrossTokenizerCandidate]) -> None:
        self.candidates = list(candidates)

    def fit(self, support_rgb: np.ndarray, support_geo: np.ndarray, support_valid: np.ndarray) -> dict[str, FittedCrossRelationTokenizer]:
        return {cand.name: FittedCrossRelationTokenizer.fit(support_rgb, support_geo, support_valid, cand) for cand in self.candidates}


def default_cross_candidates(token_dim: int = 24, seed: int = 0) -> list[CrossTokenizerCandidate]:
    return [
        CrossTokenizerCandidate("C1_Relation_MLP_Memory", "relation_mlp", token_dim, seed),
        CrossTokenizerCandidate("C2_CRT_Lite", "crt_lite", token_dim, seed, use_marginal_suppression=True),
        CrossTokenizerCandidate("C2_correspondence_residual_v2", "crt_lite_correspondence_residual_v2", token_dim, seed),
        CrossTokenizerCandidate("C3_CRT_Lite_TextAnchor", "crt_lite_text_anchor", token_dim, seed, text_anchor_enabled=False),
    ]


def flatten_grid_tokens(
    rgb: np.ndarray,
    geo: np.ndarray,
    valid: np.ndarray | None,
    expected_grid: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    geo_arr = np.asarray(geo, dtype=np.float32)
    if rgb_arr.ndim == 4:
        n, gh, gw, dr = rgb_arr.shape
        grid = gh
        rgb_flat = rgb_arr.reshape(n, gh * gw, dr)
    elif rgb_arr.ndim == 3:
        n, p, dr = rgb_arr.shape
        grid = expected_grid or int(round(np.sqrt(p)))
        rgb_flat = rgb_arr
    else:
        raise ValueError(f"rgb tokens must be [N,H,W,D] or [N,P,D], got {rgb_arr.shape}")
    if geo_arr.ndim == 4:
        geo_flat = geo_arr.reshape(geo_arr.shape[0], geo_arr.shape[1] * geo_arr.shape[2], geo_arr.shape[3])
    elif geo_arr.ndim == 3:
        geo_flat = geo_arr
    else:
        raise ValueError(f"geo tokens must be [N,H,W,D] or [N,P,D], got {geo_arr.shape}")
    if rgb_flat.shape[:2] != geo_flat.shape[:2]:
        raise ValueError("rgb and geo tokens must share [N,P].")
    if expected_grid is not None and grid != expected_grid:
        raise ValueError(f"expected grid {expected_grid}, got {grid}")
    if grid * grid != rgb_flat.shape[1]:
        raise ValueError(f"Cross tokenizer currently expects square grid, got {rgb_flat.shape[1]} patches")
    valid_flat = np.ones(rgb_flat.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(rgb_flat.shape[:2])
    return rgb_flat.astype(np.float32), geo_flat.astype(np.float32), valid_flat.astype(bool), grid
