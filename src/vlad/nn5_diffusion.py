"""Denoising score networks and reverse-diffusion clone experiments."""

import math

import torch
from torch import nn

NOISE_MIN = 0.03
NOISE_MAX = 0.28


def diffusion_noise_scale(time: torch.Tensor) -> torch.Tensor:
    """Map normalized diffusion time to the training noise schedule."""
    return NOISE_MIN + (NOISE_MAX - NOISE_MIN) * time


class PulseScoreNet(nn.Module):
    """Small 1D denoising score model conditioned on diffusion time."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.input = nn.Conv1d(1, hidden_dim, kernel_size=7, padding=3)
        self.layers = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        time = time.reshape(-1, 1).to(dtype=x.dtype, device=x.device)
        hidden = self.input(x) + self.time_embedding(time).unsqueeze(-1)
        return self.layers(hidden).squeeze(1)


def speciation_time(lambda_max: float) -> float:
    """Return the Biroli-Mezard transition scale t_s = 0.5 ln(lambda_max)."""
    if lambda_max <= 0:
        raise ValueError("lambda_max must be positive")
    return 0.5 * math.log(lambda_max)


def reverse_diffusion_clone(
    score_net: PulseScoreNet,
    initial: torch.Tensor,
    n_steps: int = 50,
) -> torch.Tensor:
    """Generate a reverse-diffusion clone using a simple Euler score update."""
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    sample = initial + NOISE_MAX * torch.randn_like(initial)
    schedule = torch.linspace(
        NOISE_MAX, NOISE_MIN, n_steps, device=initial.device, dtype=initial.dtype
    )
    with torch.no_grad():
        for sigma in schedule:
            time_value = float((sigma - NOISE_MIN) / (NOISE_MAX - NOISE_MIN))
            time = torch.full((sample.shape[0],), time_value, device=sample.device)
            step_size = 0.01 * (sigma / NOISE_MAX).square()
            sample = sample + step_size * score_net(sample, time)
            if sigma > NOISE_MIN:
                sample = sample + math.sqrt(2.0) * torch.sqrt(step_size) * torch.randn_like(sample)
    return sample
