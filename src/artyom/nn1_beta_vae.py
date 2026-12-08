"""A compact 1D beta-VAE for pulse representation learning."""

import torch
from torch import nn


class PulseVAE(nn.Module):
    """Convolutional VAE whose three latent coordinates model E, t0, and theta."""

    def __init__(self, input_length: int = 200, latent_dim: int = 3):
        super().__init__()
        if latent_dim != 3:
            raise ValueError("PulseVAE uses three latent dimensions (E, t0, theta)")
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.mu = nn.Linear(32 * 8, latent_dim)
        self.logvar = nn.Linear(32 * 8, latent_dim)
        self.decoder_input = nn.Linear(latent_dim, 32 * 8)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (32, 8)),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Upsample(size=input_length, mode="linear", align_corners=False),
        )
        self.input_length = input_length

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        hidden = self.encoder(x)
        return self.mu(hidden), self.logvar(hidden)

    def reparameterize(
        self, mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.decoder_input(z)).squeeze(1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def beta_vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """Compute reconstruction MSE plus beta-weighted KL regularization."""
    reconstruction_loss = torch.mean((reconstruction - target) ** 2)
    kl = -0.5 * torch.mean(1 + logvar - mu.square() - logvar.exp())
    return reconstruction_loss + beta * kl


def cluster_latents(z: torch.Tensor, n_components: int = 2):
    """Fit a Gaussian mixture model to latent coordinates."""
    from sklearn.mixture import GaussianMixture

    values = z.detach().cpu().numpy() if torch.is_tensor(z) else z
    return GaussianMixture(n_components=n_components, random_state=42).fit(values)
