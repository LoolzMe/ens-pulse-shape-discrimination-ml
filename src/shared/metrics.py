"""Shared evaluation metrics for pulse-shape discrimination."""

import numpy as np


def compute_fom(feature_1d: np.ndarray, y: np.ndarray) -> float:
    """Compute the standard PSD Figure of Merit for gamma and neutron classes."""
    feature = np.asarray(feature_1d, dtype=float).reshape(-1)
    labels = np.asarray(y).reshape(-1)
    if feature.size != labels.size:
        raise ValueError("feature_1d and y must contain the same number of values")
    if not np.all(np.isfinite(feature)):
        raise ValueError("feature_1d must contain only finite values")

    gamma = feature[labels == 0]
    neutron = feature[labels == 1]
    if gamma.size == 0 or neutron.size == 0:
        raise ValueError("y must contain at least one gamma (0) and one neutron (1)")

    sigma_gamma = np.std(gamma)
    sigma_neutron = np.std(neutron)
    denominator = 2.355 * (sigma_gamma + sigma_neutron)
    if denominator == 0:
        return float("inf") if np.mean(gamma) != np.mean(neutron) else 0.0
    return float(abs(np.mean(neutron) - np.mean(gamma)) / denominator)
