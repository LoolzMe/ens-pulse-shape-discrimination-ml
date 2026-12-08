"""Conditional RealNVP model for energy and triplet-fraction posteriors."""

import torch
from torch import nn


def make_double_pulse(
    pulses: torch.Tensor, separation_samples: int = 12, relative_amplitude: float = 0.8
) -> torch.Tensor:
    """Create pile-up waveforms by adding a delayed, scaled copy of each pulse."""
    if pulses.ndim != 2:
        raise ValueError("pulses must have shape (n_events, n_samples)")
    if not 0 < separation_samples < pulses.shape[1]:
        raise ValueError("separation_samples must be an interior sample offset")
    if relative_amplitude < 0:
        raise ValueError("relative_amplitude must be non-negative")
    delayed = torch.zeros_like(pulses)
    delayed[:, separation_samples:] = pulses[:, :-separation_samples]
    return pulses + relative_amplitude * delayed


class _AffineCoupling(nn.Module):
    def __init__(self, dimension: int, context_dim: int, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("mask", mask)
        self.network = nn.Sequential(
            nn.Linear(dimension + context_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2 * dimension),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        masked = x * self.mask
        scale, translation = self.network(torch.cat((masked, context), dim=-1)).chunk(
            2, dim=-1
        )
        scale = torch.tanh(scale) * (1.0 - self.mask)
        translation = translation * (1.0 - self.mask)
        y = masked + (1.0 - self.mask) * (x * torch.exp(scale) + translation)
        return y, scale.sum(dim=-1)

    def inverse(self, y: torch.Tensor, context: torch.Tensor):
        masked = y * self.mask
        scale, translation = self.network(torch.cat((masked, context), dim=-1)).chunk(
            2, dim=-1
        )
        scale = torch.tanh(scale) * (1.0 - self.mask)
        translation = translation * (1.0 - self.mask)
        x = masked + (1.0 - self.mask) * ((y - translation) * torch.exp(-scale))
        return x, -scale.sum(dim=-1)


class RealNVP(nn.Module):
    """Conditional flow between a 2D Gaussian and (E, theta) coordinates."""

    def __init__(
        self, context_dim: int, dimension: int = 2, n_layers: int = 4
    ):
        super().__init__()
        if dimension != 2 or n_layers < 2:
            raise ValueError("RealNVP expects dimension=2 and at least two coupling layers")
        masks = [
            torch.tensor([(index + layer) % 2 for index in range(dimension)],
                         dtype=torch.float32)
            for layer in range(n_layers)
        ]
        self.layers = nn.ModuleList(
            [_AffineCoupling(dimension, context_dim, mask) for mask in masks]
        )
        self.dimension = dimension

    def forward(
        self, noise: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = noise
        log_det = torch.zeros(noise.shape[0], device=noise.device, dtype=noise.dtype)
        for layer in self.layers:
            value, increment = layer(value, context)
            log_det = log_det + increment
        return value, log_det

    def inverse(
        self, value: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = value
        log_det = torch.zeros(value.shape[0], device=value.device, dtype=value.dtype)
        for layer in reversed(self.layers):
            noise, increment = layer.inverse(noise, context)
            log_det = log_det + increment
        return noise, log_det

    def log_prob(self, value: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        noise, inverse_log_det = self.inverse(value, context)
        base_log_prob = -0.5 * (
            noise.square() + torch.log(torch.tensor(2.0 * torch.pi, device=noise.device))
        ).sum(dim=-1)
        return base_log_prob + inverse_log_det

    def sample(self, context: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        repeated_context = context.repeat_interleave(n_samples, dim=0)
        noise = torch.randn(
            repeated_context.shape[0], self.dimension,
            device=context.device, dtype=context.dtype
        )
        return self(noise, repeated_context)[0]
