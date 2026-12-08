"""Self-supervised InfoNCE representations for pulse waveforms."""

import torch
from torch import nn
from torch.nn import functional as F


class InfoNCE(nn.Module):
    """Convolutional pulse encoder and projection head for contrastive learning."""

    def __init__(self, embedding_dim: int = 32, projection_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, embedding_dim, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, projection_dim),
        )

    def forward(
        self, x: torch.Tensor, return_embedding: bool = False
    ) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        embedding = self.encoder(x)
        if return_embedding:
            return embedding
        return F.normalize(self.projector(embedding), dim=1)

    @staticmethod
    def augment(
        x: torch.Tensor, max_shift: int = 8, noise_std: float = 0.02
    ) -> torch.Tensor:
        """Create a positive view by shifting and adding Gaussian noise."""
        shifts = torch.randint(
            -max_shift, max_shift + 1, (x.shape[0],), device=x.device
        )
        shifted = torch.stack(
            [torch.roll(row, int(shift), dims=-1) for row, shift in zip(x, shifts)]
        )
        return shifted + noise_std * torch.randn_like(shifted)


def info_nce_loss(
    model: InfoNCE, view_a: torch.Tensor, view_b: torch.Tensor, temperature: float = 0.1
) -> torch.Tensor:
    """Compute symmetric in-batch NT-Xent/InfoNCE loss."""
    if view_a.shape[0] < 2:
        raise ValueError("InfoNCE requires at least two positive pairs")
    z_a, z_b = model(view_a), model(view_b)
    z = torch.cat((z_a, z_b), dim=0)
    logits = z @ z.T / temperature
    logits.fill_diagonal_(float("-inf"))
    batch = view_a.shape[0]
    targets = torch.cat(
        (
            torch.arange(batch, 2 * batch, device=z.device),
            torch.arange(batch, device=z.device),
        )
    )
    return F.cross_entropy(logits, targets)
