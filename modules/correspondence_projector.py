from __future__ import annotations

"""
Support-only learned RGB-3D correspondence projector.

Purpose:
Map frozen RGB patch features and learned z_geo tokens into relation tokens
z_cross. H_cross is later computed by comparing z_cross with normal support
correspondence memory, not by fusing H_rgb/H_geo heatmaps.

Example:
model = CorrespondenceProjector.fit(pairs, support_rgb, support_geo, grid=16)
z_cross = model.transform(query_rgb, query_geo)
"""

from dataclasses import dataclass

import numpy as np

from modules.cross_pair_sampler import CrossPairBatch


EPS = 1e-6


@dataclass(frozen=True)
class CorrespondenceProjectorConfig:
    relation_dim: int = 32
    seed: int = 0
    ridge: float = 1e-3
    use_bidirectional_prediction: bool = True
    use_marginal_suppression: bool = True
    use_position_encoding: bool = True


@dataclass
class CorrespondenceProjector:
    config: CorrespondenceProjectorConfig
    grid: int
    rgb_mean: np.ndarray
    rgb_std: np.ndarray
    geo_mean: np.ndarray
    geo_std: np.ndarray
    rgb_basis: np.ndarray
    geo_basis: np.ndarray
    relation_mean: np.ndarray
    relation_std: np.ndarray
    relation_basis: np.ndarray
    classifier_weight: np.ndarray
    marginal_beta: np.ndarray
    diagnostics: dict[str, float]

    @classmethod
    def fit(
        cls,
        pairs: CrossPairBatch,
        support_rgb: np.ndarray,
        support_geo: np.ndarray,
        grid: int,
        config: CorrespondenceProjectorConfig | None = None,
    ) -> "CorrespondenceProjector":
        cfg = config or CorrespondenceProjectorConfig()
        aligned_rgb = np.asarray(support_rgb, dtype=np.float32).reshape(-1, support_rgb.shape[-1])
        aligned_geo = np.asarray(support_geo, dtype=np.float32).reshape(-1, support_geo.shape[-1])
        rgb_mean, rgb_std = robust_standardize_fit(aligned_rgb)
        geo_mean, geo_std = robust_standardize_fit(aligned_geo)
        rgb_z = (aligned_rgb - rgb_mean) / rgb_std
        geo_z = (aligned_geo - geo_mean) / geo_std
        rgb_basis, geo_basis = fit_cross_bases(rgb_z, geo_z, cfg.relation_dim)

        rel_raw = relation_features(pairs.rgb, pairs.geo, pairs.pos, grid, rgb_mean, rgb_std, geo_mean, geo_std, rgb_basis, geo_basis, cfg)
        rel_mean, rel_std = robust_standardize_fit(rel_raw)
        rel_z = (rel_raw - rel_mean) / rel_std
        unary = unary_marginals(pairs.rgb, pairs.geo, rgb_mean, rgb_std, geo_mean, geo_std)
        marginal_beta = np.zeros((unary.shape[1] + 1, rel_z.shape[1]), dtype=np.float32)
        if cfg.use_marginal_suppression:
            x = np.concatenate([unary, np.ones((unary.shape[0], 1), dtype=np.float32)], axis=1)
            marginal_beta = ridge_solve(x, rel_z, cfg.ridge)
            rel_z = rel_z - x @ marginal_beta
        rel_basis = pca_basis(rel_z, min(cfg.relation_dim, rel_z.shape[1]))
        rel_token = rel_z @ rel_basis
        clf_x = np.concatenate([rel_token, np.ones((rel_token.shape[0], 1), dtype=np.float32)], axis=1)
        y = 2.0 * pairs.label.reshape(-1, 1) - 1.0
        clf_w = ridge_solve(clf_x, y, cfg.ridge).reshape(-1)
        logits = clf_x @ clf_w
        pred = (logits > 0).astype(np.float32)
        acc = float(np.mean(pred == pairs.label)) if pairs.label.size else float("nan")
        diagnostics = {
            "pair_classifier_accuracy": acc,
            "positive_pairs": float(pairs.counts.get("positive", 0)),
            "negative_pairs": float(sum(v for k, v in pairs.counts.items() if k != "positive")),
            "bidirectional_prediction_mse": bidirectional_prediction_mse(rgb_z, geo_z, rgb_basis, geo_basis)
            if cfg.use_bidirectional_prediction
            else float("nan"),
            "marginal_suppression_norm": float(np.linalg.norm(marginal_beta)),
        }
        return cls(
            config=cfg,
            grid=grid,
            rgb_mean=rgb_mean.astype(np.float32),
            rgb_std=rgb_std.astype(np.float32),
            geo_mean=geo_mean.astype(np.float32),
            geo_std=geo_std.astype(np.float32),
            rgb_basis=rgb_basis.astype(np.float32),
            geo_basis=geo_basis.astype(np.float32),
            relation_mean=rel_mean.astype(np.float32),
            relation_std=rel_std.astype(np.float32),
            relation_basis=rel_basis.astype(np.float32),
            classifier_weight=clf_w.astype(np.float32),
            marginal_beta=marginal_beta.astype(np.float32),
            diagnostics=diagnostics,
        )

    def transform(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        arr_rgb = np.asarray(rgb, dtype=np.float32)
        arr_geo = np.asarray(geo, dtype=np.float32)
        if arr_rgb.ndim != 2 or arr_geo.ndim != 2 or arr_rgb.shape[0] != arr_geo.shape[0]:
            raise ValueError("rgb and geo must be [P, D] with the same patch count.")
        pos = np.arange(arr_rgb.shape[0], dtype=np.int64)
        rel = relation_features(
            arr_rgb,
            arr_geo,
            pos,
            self.grid,
            self.rgb_mean,
            self.rgb_std,
            self.geo_mean,
            self.geo_std,
            self.rgb_basis,
            self.geo_basis,
            self.config,
        )
        rel_z = (rel - self.relation_mean) / self.relation_std
        if self.config.use_marginal_suppression:
            unary = unary_marginals(arr_rgb, arr_geo, self.rgb_mean, self.rgb_std, self.geo_mean, self.geo_std)
            x = np.concatenate([unary, np.ones((unary.shape[0], 1), dtype=np.float32)], axis=1)
            rel_z = rel_z - x @ self.marginal_beta
        tokens = rel_z @ self.relation_basis
        return np.nan_to_num(tokens.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def mismatch_probability(self, rgb: np.ndarray, geo: np.ndarray) -> np.ndarray:
        tokens = self.transform(rgb, geo)
        x = np.concatenate([tokens, np.ones((tokens.shape[0], 1), dtype=np.float32)], axis=1)
        logits = x @ self.classifier_weight
        return (1.0 / (1.0 + np.exp(np.clip(logits, -40.0, 40.0)))).astype(np.float32)


def robust_standardize_fit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(values, dtype=np.float32)
    med = np.nanmedian(vals, axis=0, keepdims=True)
    mad = np.nanmedian(np.abs(vals - med), axis=0, keepdims=True)
    std = np.nanstd(vals, axis=0, keepdims=True)
    scale = np.maximum(np.maximum(1.4826 * mad, std), EPS)
    return np.nan_to_num(med, nan=0.0).astype(np.float32), np.nan_to_num(scale, nan=1.0).astype(np.float32)


def fit_cross_bases(rgb_z: np.ndarray, geo_z: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    cross = (rgb_z.T @ geo_z) / max(rgb_z.shape[0] - 1, 1)
    try:
        u, _s, vt = np.linalg.svd(cross, full_matrices=False)
    except np.linalg.LinAlgError:
        out = min(dim, rgb_z.shape[1], geo_z.shape[1])
        return np.eye(rgb_z.shape[1], out, dtype=np.float32), np.eye(geo_z.shape[1], out, dtype=np.float32)
    out = max(1, min(dim, u.shape[1], vt.shape[0]))
    return u[:, :out].astype(np.float32), vt.T[:, :out].astype(np.float32)


def relation_features(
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
    cfg: CorrespondenceProjectorConfig,
) -> np.ndarray:
    rgb_proj = ((rgb - rgb_mean) / rgb_std) @ rgb_basis
    geo_proj = ((geo - geo_mean) / geo_std) @ geo_basis
    rgb_norm = l2_normalize(rgb_proj)
    geo_norm = l2_normalize(geo_proj)
    cos = np.sum(rgb_norm * geo_norm, axis=1, keepdims=True)
    parts = [rgb_proj, geo_proj, np.abs(rgb_proj - geo_proj), rgb_proj * geo_proj, cos]
    if cfg.use_position_encoding:
        parts.append(position_encoding(pos, grid))
    return np.nan_to_num(np.concatenate(parts, axis=1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def unary_marginals(rgb: np.ndarray, geo: np.ndarray, rgb_mean: np.ndarray, rgb_std: np.ndarray, geo_mean: np.ndarray, geo_std: np.ndarray) -> np.ndarray:
    rz = (rgb - rgb_mean) / rgb_std
    gz = (geo - geo_mean) / geo_std
    return np.stack(
        [
            np.linalg.norm(rz, axis=1),
            np.linalg.norm(gz, axis=1),
            np.mean(np.abs(rz), axis=1),
            np.mean(np.abs(gz), axis=1),
        ],
        axis=1,
    ).astype(np.float32)


def position_encoding(pos: np.ndarray, grid: int) -> np.ndarray:
    p = np.asarray(pos, dtype=np.int64)
    y = (p // grid).astype(np.float32) / max(grid - 1, 1)
    x = (p % grid).astype(np.float32) / max(grid - 1, 1)
    return np.stack([x, y, np.sin(np.pi * x), np.cos(np.pi * x), np.sin(np.pi * y), np.cos(np.pi * y)], axis=1)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)


def ridge_solve(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    xtx = x.T @ x
    reg = np.eye(xtx.shape[0], dtype=np.float32) * float(ridge)
    return np.linalg.solve(xtx + reg, x.T @ y).astype(np.float32)


def pca_basis(values: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(x, full_matrices=False)
        basis = vt[:dim].T
    except np.linalg.LinAlgError:
        basis = np.eye(x.shape[1], dim, dtype=np.float32)
    return basis[:, :dim].astype(np.float32)


def bidirectional_prediction_mse(rgb_z: np.ndarray, geo_z: np.ndarray, rgb_basis: np.ndarray, geo_basis: np.ndarray) -> float:
    rp = rgb_z @ rgb_basis
    gp = geo_z @ geo_basis
    w_rg = ridge_solve(np.concatenate([rp, np.ones((rp.shape[0], 1), dtype=np.float32)], axis=1), gp, 1e-3)
    w_gr = ridge_solve(np.concatenate([gp, np.ones((gp.shape[0], 1), dtype=np.float32)], axis=1), rp, 1e-3)
    pred_g = np.concatenate([rp, np.ones((rp.shape[0], 1), dtype=np.float32)], axis=1) @ w_rg
    pred_r = np.concatenate([gp, np.ones((gp.shape[0], 1), dtype=np.float32)], axis=1) @ w_gr
    return float(0.5 * (np.mean((pred_g - gp) ** 2) + np.mean((pred_r - rp) ** 2)))

