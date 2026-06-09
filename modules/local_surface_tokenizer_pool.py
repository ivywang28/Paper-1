from __future__ import annotations

"""
Candidate pool for learned local surface tokenizers used by FG-TREM H_geo.
"""

from dataclasses import dataclass

import numpy as np

from modules.local_surface_encoder import LocalSurfaceEncoder, LocalSurfaceEncoderConfig


@dataclass(frozen=True)
class SurfaceTokenizerCandidate:
    name: str
    architecture: str = "pointnet"
    token_dim: int = 24
    seed: int = 0
    masked_reconstruction: bool = True
    augmentation_consistency: bool = True
    local_compactness: bool = True
    use_normal_input: bool = False


@dataclass
class FittedSurfaceTokenizer:
    candidate: SurfaceTokenizerCandidate
    encoder: LocalSurfaceEncoder

    def transform(self, local_points: np.ndarray, local_valid: np.ndarray) -> np.ndarray:
        return self.encoder.transform(local_points, local_valid).z_geo


class LocalSurfaceTokenizerPool:
    def __init__(self, candidates: list[SurfaceTokenizerCandidate]) -> None:
        self.candidates = list(candidates)

    def fit(self, local_points: np.ndarray, local_valid: np.ndarray) -> dict[str, FittedSurfaceTokenizer]:
        out: dict[str, FittedSurfaceTokenizer] = {}
        for cand in self.candidates:
            encoder = LocalSurfaceEncoder.fit(
                local_points,
                local_valid,
                LocalSurfaceEncoderConfig(
                    architecture=cand.architecture,  # type: ignore[arg-type]
                    token_dim=cand.token_dim,
                    point_feature_dim=cand.token_dim,
                    seed=cand.seed,
                    masked_reconstruction=cand.masked_reconstruction,
                    augmentation_consistency=cand.augmentation_consistency,
                    local_compactness=cand.local_compactness,
                    use_normal_input=cand.use_normal_input,
                    use_normal_aux_target=True,
                ),
            )
            out[cand.name] = FittedSurfaceTokenizer(cand, encoder)
        return out


def default_geo_candidates(token_dim: int = 24, seed: int = 0) -> list[SurfaceTokenizerCandidate]:
    return [
        SurfaceTokenizerCandidate("G4_Raw_PointNet_MAE", "pointnet", token_dim, seed),
        SurfaceTokenizerCandidate("G5_Raw_EdgeConv_MAE", "edgeconv", token_dim, seed),
        SurfaceTokenizerCandidate("G6_Raw_TinyPointTransformer_MAE", "tiny_point_transformer", token_dim, seed),
    ]
