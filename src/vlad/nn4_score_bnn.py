"""Likelihood-ratio, Fisher-information, Laplace, and OBD utilities."""

import torch
from torch import nn
from torch.nn import functional as F


class LikelihoodRatioMLP(nn.Module):
    """Two-layer BCE classifier whose logit estimates a log-likelihood ratio."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def log_likelihood_ratio(self, x: torch.Tensor) -> torch.Tensor:
        return self(x)


def fisher_information_audit(
    model: nn.Module, feature_sets: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Estimate input Fisher information by mean squared logit gradients."""
    result = {}
    for name, features in feature_sets.items():
        inputs = features.detach().clone().requires_grad_(True)
        logits = model(inputs)
        gradients = torch.autograd.grad(logits.sum(), inputs)[0]
        result[name] = gradients.square().mean(dim=0).detach()
    return result


def diagonal_fisher(
    model: nn.Module, features: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Estimate diagonal parameter Fisher information from BCE gradients."""
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("features must be a non-empty matrix")
    if len(labels) != len(features):
        raise ValueError("features and labels must have the same number of rows")
    labels = labels.to(dtype=features.dtype).reshape(-1)
    named_parameters = tuple(model.named_parameters())
    parameters = tuple(parameter for _, parameter in named_parameters)
    fisher = {name: torch.zeros_like(parameter) for name, parameter in named_parameters}
    for start in range(0, len(features), 128):
        end = min(start + 128, len(features))
        per_example_loss = F.binary_cross_entropy_with_logits(
            model(features[start:end]), labels[start:end], reduction="none"
        )
        gradients = torch.autograd.grad(
            per_example_loss,
            parameters,
            grad_outputs=torch.eye(
                end - start, device=features.device, dtype=features.dtype
            ),
            is_grads_batched=True,
        )
        for (name, _), gradient in zip(named_parameters, gradients):
            fisher[name] += gradient.detach().square().sum(dim=0)
    return {name: value / len(features) for name, value in fisher.items()}


def laplace_predictive_variance(
    model: nn.Module,
    x: torch.Tensor,
    fisher: dict[str, torch.Tensor],
    prior_precision: float = 1.0,
) -> torch.Tensor:
    """Approximate logit variance under a diagonal Laplace weight posterior."""
    parameters = dict(model.named_parameters())
    variances = []
    for sample in x:
        model.zero_grad(set_to_none=True)
        model(sample.unsqueeze(0)).sum().backward()
        variance = torch.zeros((), device=sample.device, dtype=sample.dtype)
        for name, parameter in parameters.items():
            if parameter.grad is not None:
                precision = fisher[name].to(parameter.device) + prior_precision
                variance = variance + (parameter.grad.square() / precision).sum()
        variances.append(variance.detach())
    model.zero_grad(set_to_none=True)
    return torch.stack(variances)


def obd_prune(
    model: nn.Module,
    fisher: dict[str, torch.Tensor],
    fraction: float = 0.92,
) -> dict[str, torch.Tensor]:
    """Zero the lowest-saliency weights, capped at the p_c=0.92 transition."""
    if not 0.0 <= fraction <= 0.92:
        raise ValueError("fraction must lie between 0 and the p_c=0.92 limit")
    parameters = dict(model.named_parameters())
    saliencies = {
        name: 0.5 * fisher[name].to(parameter.device) * parameter.detach().square()
        for name, parameter in parameters.items()
        if parameter.requires_grad
    }
    flattened = torch.cat([value.reshape(-1) for value in saliencies.values()])
    n_prune = int(fraction * flattened.numel())
    masks = {}
    flattened_mask = torch.ones_like(flattened, dtype=torch.bool)
    if n_prune:
        flattened_mask[torch.argsort(flattened)[:n_prune]] = False
    offset = 0
    with torch.no_grad():
        for name, parameter in parameters.items():
            if name in saliencies:
                size = parameter.numel()
                mask = flattened_mask[offset : offset + size].reshape_as(parameter)
                masks[name] = mask
                parameter.mul_(mask)
                offset += size
    return masks
