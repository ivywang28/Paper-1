from __future__ import annotations

"""
Candidate relation-token builders for FG-TREM H_cross.

These tokenizers consume aligned RGB and Geo feature tokens. They never consume
H_rgb/H_geo heatmaps, GT masks, or anomaly labels.
"""

from dataclasses import dataclass

import numpy as np

from modules.correspondence_projector import CorrespondenceProjector, CorrespondenceProjectorConfig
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
    projector: CorrespondenceProjector
    grid: int

    @classmethod
    def fit(
        cls,
        support_rgb: np.ndarray,
        support_geo: np.ndarray,
        support_valid: np.ndarray,
        candidate: CrossTokenizerCandidate,
    ) -> "FittedCrossRelationTokenizer":
        rgb, geo, valid, grid = flatten_grid_tokens(support_rgb, support_geo, support_valid)
        pairs = sample_cross_pairs(rgb, geo, valid, grid=grid, seed=candidate.seed)
        cfg = CorrespondenceProjectorConfig(
            relation_dim=candidate.relation_dim,
            seed=candidate.seed,
            use_bidirectional_prediction=candidate.use_bidirectional_prediction,
            use_marginal_suppression=candidate.use_marginal_suppression,
            use_position_encoding=candidate.use_position_encoding,
        )
        projector = CorrespondenceProjector.fit(pairs, rgb, geo, grid=grid, config=cfg)
        return cls(candidate, projector, grid)

    def transform(self, rgb_tokens: np.ndarray, geo_tokens: np.ndarray) -> np.ndarray:
        rgb, geo, _valid, grid = flatten_grid_tokens(rgb_tokens, geo_tokens, None, expected_grid=self.grid)
        rows = [self.projector.transform(rgb[idx], geo[idx]).reshape(grid, grid, -1) for idx in range(rgb.shape[0])]
        return np.asarray(rows, dtype=np.float32)


class CrossRelationTokenizerPool:
    def __init__(self, candidates: list[CrossTokenizerCandidate]) -> None:
        self.candidates = list(candidates)

    def fit(self, support_rgb: np.ndarray, support_geo: np.ndarray, support_valid: np.ndarray) -> dict[str, FittedCrossRelationTokenizer]:
        return {cand.name: FittedCrossRelationTokenizer.fit(support_rgb, support_geo, support_valid, cand) for cand in self.candidates}


def default_cross_candidates(token_dim: int = 24, seed: int = 0) -> list[CrossTokenizerCandidate]:
    return [
        CrossTokenizerCandidate("C1_Relation_MLP_Memory", "relation_mlp", token_dim, seed),
        CrossTokenizerCandidate("C2_CRT_Lite", "crt_lite", token_dim, seed, use_marginal_suppression=True),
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
