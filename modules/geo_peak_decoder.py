from __future__ import annotations

"""
Geometry-only peak decoder for FG-TREM H_geo.
"""

from dataclasses import dataclass

import numpy as np

from modules.fg_trem_token_bank import FGTREMTokenBank
from modules.geo_peak_redistribution import peak_aware_redistribution


@dataclass(frozen=True)
class GeoPeakDecoderConfig:
    mode: str = "combined"
    splat_radius: int = 1


class GeoPeakDecoder:
    def __init__(self, config: GeoPeakDecoderConfig | None = None) -> None:
        self.config = config or GeoPeakDecoderConfig()

    def decode(self, patch_score: np.ndarray, bank: FGTREMTokenBank) -> np.ndarray:
        scores = np.asarray(patch_score, dtype=np.float32)
        if scores.ndim == 2:
            scores = scores[None, ...]
        peaks = []
        for idx in range(scores.shape[0]):
            _region, peak, _weights = peak_aware_redistribution(
                scores[idx],
                bank.local_points[idx],
                bank.local_valid[idx],
                bank.token_pixel_coords[idx],
                image_shape=infer_image_shape(bank, idx),
                channel_names=bank.channel_names,
                mode=self.config.mode,  # type: ignore[arg-type]
                splat_radius=self.config.splat_radius,
            )
            peaks.append(peak)
        return np.asarray(peaks, dtype=np.float32)


def infer_image_shape(bank: FGTREMTokenBank, idx: int) -> tuple[int, int]:
    coords = bank.token_pixel_coords[idx]
    if coords.size == 0:
        gh, gw = bank.valid_patch.shape[1:3]
        return gh, gw
    max_x = int(np.nanmax(coords[..., 0])) if np.isfinite(coords[..., 0]).any() else bank.valid_patch.shape[2] - 1
    max_y = int(np.nanmax(coords[..., 1])) if np.isfinite(coords[..., 1]).any() else bank.valid_patch.shape[1] - 1
    return max(max_y + 1, bank.valid_patch.shape[1]), max(max_x + 1, bank.valid_patch.shape[2])
