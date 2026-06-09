from __future__ import annotations

"""
H_geo local surface residual head for FG-TREM.
"""

from dataclasses import dataclass

import numpy as np

from modules.fg_trem_token_bank import FGTREMTokenBank
from modules.geo_peak_decoder import GeoPeakDecoder, GeoPeakDecoderConfig
from modules.tri_residual_memory import TriResidualMemory


@dataclass(frozen=True)
class GeoResidualHeadConfig:
    memory_mode: str = "position"
    distance: str = "knn"
    k_neighbors: int = 1
    neighbor_radius: int = 0
    calibration: str = "position_mad"
    valid_aware: bool = True
    valid_ratio_filter_quantile: float | None = 10.0
    peak_mode: str = "combined"


@dataclass(frozen=True)
class GeoResidualMaps:
    region: np.ndarray
    peak: np.ndarray


@dataclass
class GeoSurfaceResidualHead:
    memory: TriResidualMemory
    config: GeoResidualHeadConfig

    @classmethod
    def fit(
        cls,
        support_geo_tokens: np.ndarray,
        support_valid: np.ndarray | None = None,
        support_bank: FGTREMTokenBank | None = None,
        config: GeoResidualHeadConfig | None = None,
    ) -> "GeoSurfaceResidualHead":
        cfg = config or GeoResidualHeadConfig()
        memory = TriResidualMemory.fit(
            support_geo_tokens,
            support_valid,
            mode=cfg.memory_mode,  # type: ignore[arg-type]
            distance=cfg.distance,  # type: ignore[arg-type]
            k_neighbors=cfg.k_neighbors,
            neighbor_radius=cfg.neighbor_radius,
            support_valid_ratio=None if support_bank is None else support_bank.valid_ratio,
            valid_ratio_filter_quantile=cfg.valid_ratio_filter_quantile,
        )
        return cls(memory, cfg)

    def score(
        self,
        query_geo_tokens: np.ndarray,
        query_valid: np.ndarray | None = None,
        query_bank: FGTREMTokenBank | None = None,
    ) -> GeoResidualMaps:
        region = self.memory.score(
            query_geo_tokens,
            query_valid,
            calibration=self.config.calibration,
            query_valid_ratio=None if query_bank is None else query_bank.valid_ratio,
            valid_aware=self.config.valid_aware,
        )
        if query_bank is None:
            peak = region.copy()
        else:
            peak = GeoPeakDecoder(GeoPeakDecoderConfig(mode=self.config.peak_mode)).decode(region, query_bank)
            if peak.shape[0] == 1:
                peak = peak[0]
        return GeoResidualMaps(region=region.astype(np.float32), peak=np.asarray(peak, dtype=np.float32))
