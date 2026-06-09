from __future__ import annotations

"""
H_cross correspondence residual head for FG-TREM.
"""

from dataclasses import dataclass

import numpy as np

from modules.cross_relation_memory import CrossRelationMemory
from modules.cross_relation_tokenizer_pool import CrossTokenizerCandidate, FittedCrossRelationTokenizer, flatten_grid_tokens


@dataclass(frozen=True)
class CrossResidualHeadConfig:
    candidate: str = "relation_mlp"
    relation_dim: int = 24
    k_neighbors: int = 1
    memory_mode: str = "position"
    neighbor_radius: int = 0
    calibration: str = "position_mad"
    seed: int = 0
    use_bidirectional_prediction: bool = True
    use_marginal_suppression: bool = True
    use_position_encoding: bool = True
    text_anchor_enabled: bool = False


@dataclass
class CrossCorrespondenceResidualHead:
    tokenizer: FittedCrossRelationTokenizer
    memory: CrossRelationMemory
    config: CrossResidualHeadConfig

    @classmethod
    def fit(
        cls,
        support_rgb_tokens: np.ndarray,
        support_geo_tokens: np.ndarray,
        support_valid: np.ndarray,
        config: CrossResidualHeadConfig | None = None,
    ) -> "CrossCorrespondenceResidualHead":
        cfg = config or CrossResidualHeadConfig()
        cand = CrossTokenizerCandidate(
            name=cross_candidate_name(cfg.candidate),
            candidate=cfg.candidate,
            relation_dim=cfg.relation_dim,
            seed=cfg.seed,
            use_bidirectional_prediction=cfg.use_bidirectional_prediction,
            use_marginal_suppression=cfg.use_marginal_suppression,
            use_position_encoding=cfg.use_position_encoding,
            text_anchor_enabled=cfg.text_anchor_enabled,
        )
        tokenizer = FittedCrossRelationTokenizer.fit(support_rgb_tokens, support_geo_tokens, support_valid, cand)
        z_cross = tokenizer.transform(support_rgb_tokens, support_geo_tokens)
        _rgb, _geo, valid, grid = flatten_grid_tokens(support_rgb_tokens, support_geo_tokens, support_valid)
        memory = CrossRelationMemory.fit(
            z_cross.reshape(z_cross.shape[0], grid * grid, z_cross.shape[-1]),
            valid,
            grid=grid,
            mode=cfg.memory_mode,
            k_neighbors=cfg.k_neighbors,
            neighbor_radius=cfg.neighbor_radius,
        )
        return cls(tokenizer, memory, cfg)

    def score(self, query_rgb_tokens: np.ndarray, query_geo_tokens: np.ndarray, query_valid: np.ndarray | None = None) -> np.ndarray:
        z_cross = self.tokenizer.transform(query_rgb_tokens, query_geo_tokens)
        _rgb, _geo, valid, grid = flatten_grid_tokens(query_rgb_tokens, query_geo_tokens, query_valid, expected_grid=self.memory.grid)
        rows = []
        flat = z_cross.reshape(z_cross.shape[0], grid * grid, z_cross.shape[-1])
        for idx in range(flat.shape[0]):
            rows.append(self.memory.score(flat[idx], valid[idx], calibration=self.config.calibration).reshape(grid, grid))
        return np.asarray(rows, dtype=np.float32)


def cross_candidate_name(candidate: str) -> str:
    if candidate == "crt_lite_correspondence_residual_v2_abs_only":
        return "C2_correspondence_residual_v2_abs_only"
    if candidate == "crt_lite_correspondence_residual_v2_no_neighbor":
        return "C2_correspondence_residual_v2_no_neighbor"
    if candidate == "crt_lite_correspondence_residual_v2_no_interaction":
        return "C2_correspondence_residual_v2_no_interaction"
    if candidate == "crt_lite_correspondence_residual_v2":
        return "C2_correspondence_residual_v2"
    if candidate == "crt_lite_l2_token_norm":
        return "C2_CRT_Lite_L2_Token_Norm"
    if candidate == "crt_lite_layernorm_token":
        return "C2_CRT_Lite_LayerNorm_Token"
    if candidate == "crt_lite_layernorm_output":
        return "C2_CRT_Lite_LayerNorm_Output"
    if candidate == "crt_lite":
        return "C2_CRT_Lite"
    if candidate == "crt_lite_text_anchor":
        return "C3_CRT_Lite_TextAnchor"
    return "C1_Relation_MLP_Memory"
