from __future__ import annotations

"""
H_rgb appearance residual head for FG-TREM.

It consumes aligned RGB/DINO-like patch tokens and normal support memory. It
does not consume geometry residual maps or final fusion outputs.
"""

from dataclasses import dataclass

import numpy as np

from modules.tri_residual_memory import TriResidualMemory


@dataclass(frozen=True)
class RGBResidualHeadConfig:
    memory_mode: str = "position"
    distance: str = "knn"
    k_neighbors: int = 1
    calibration: str = "position_mad"
    valid_aware: bool = False


@dataclass
class RGBFoundationResidualHead:
    memory: TriResidualMemory
    config: RGBResidualHeadConfig

    @classmethod
    def fit(
        cls,
        support_rgb_tokens: np.ndarray,
        support_valid: np.ndarray | None = None,
        config: RGBResidualHeadConfig | None = None,
    ) -> "RGBFoundationResidualHead":
        cfg = config or RGBResidualHeadConfig()
        memory = TriResidualMemory.fit(
            support_rgb_tokens,
            support_valid,
            mode=cfg.memory_mode,  # type: ignore[arg-type]
            distance=cfg.distance,  # type: ignore[arg-type]
            k_neighbors=cfg.k_neighbors,
        )
        return cls(memory, cfg)

    def score(self, query_rgb_tokens: np.ndarray, query_valid: np.ndarray | None = None) -> np.ndarray:
        return self.memory.score(
            query_rgb_tokens,
            query_valid,
            calibration=self.config.calibration,
            valid_aware=self.config.valid_aware,
        ).astype(np.float32)
