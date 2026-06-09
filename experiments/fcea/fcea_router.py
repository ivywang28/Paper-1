from __future__ import annotations

import torch
from torch import nn


class FeatureConditionedEvidenceArbitrator(nn.Module):
    """Small MLP router for feature-conditioned modality evidence arbitration.

    Inputs:
        features: Tensor[B, D], route features such as modality evidence,
            reliability proxies, conflict score, and semantic/context one-hot.
        evidence: Tensor[B, 3], modality-specific anomaly evidence ordered as
            [rgb, geometry, shared_fusion].

    Outputs:
        weights: Tensor[B, 3], soft arbitration weights.
        score: Tensor[B], weighted anomaly evidence.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        dropout: float = 0.05,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, features: torch.Tensor, evidence: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        logits = self.net(features)
        weights = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)
        output = {"logits": logits, "weights": weights}
        if evidence is not None:
            output["score"] = (weights * evidence).sum(dim=-1)
        return output


def entropy_penalty(weights: torch.Tensor) -> torch.Tensor:
    """Return mean entropy for optional anti-collapse regularization."""
    safe = weights.clamp_min(1e-8)
    return -(safe * safe.log()).sum(dim=-1).mean()
