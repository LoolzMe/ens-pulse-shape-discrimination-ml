"""Translation-equivariant convolutional classifier for detector pulses."""

import torch
from torch import nn


class PulseCNN(nn.Module):
    """1D convolutional classifier using global pooling for shift tolerance."""

    def __init__(self, n_classes: int = 2, embedding_dim: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, embedding_dim, kernel_size=7, padding=3),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(
        self, x: torch.Tensor, return_embedding: bool = False
    ) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        embedding = self.pool(self.features(x)).squeeze(-1)
        if return_embedding:
            return embedding
        return self.classifier(embedding)
