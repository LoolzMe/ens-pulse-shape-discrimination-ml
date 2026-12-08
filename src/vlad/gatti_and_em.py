"""Optimal Gatti filtering and iterative Bayesian spectrum unfolding."""

import numpy as np


def gatti_filter(
    s_neutron: np.ndarray,
    s_gamma: np.ndarray,
    sigma2: np.ndarray | float,
) -> np.ndarray:
    """Return the optimal filter w*(t) = (s_n(t) - s_gamma(t)) / sigma^2(t)."""
    neutron = np.asarray(s_neutron, dtype=float)
    gamma = np.asarray(s_gamma, dtype=float)
    variance = np.asarray(sigma2, dtype=float)
    if neutron.shape != gamma.shape:
        raise ValueError("s_neutron and s_gamma must have matching shapes")
    if np.any(variance <= 0):
        raise ValueError("sigma2 must be strictly positive")
    return (neutron - gamma) / variance


def omnifold_unfold(
    observed: np.ndarray,
    response: np.ndarray,
    prior: np.ndarray | None = None,
    n_iter: int = 4,
) -> np.ndarray:
    """Unfold observed-bin counts by iterative Bayesian response reweighting.

    ``response[j, i]`` is the probability of observing bin ``j`` for truth bin
    ``i``; each truth-bin column is normalized internally.
    """
    data = np.asarray(observed, dtype=float).reshape(-1)
    matrix = np.asarray(response, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != data.size:
        raise ValueError("response must have shape (observed_bins, truth_bins)")
    if np.any(data < 0) or np.any(matrix < 0):
        raise ValueError("observed counts and response probabilities must be non-negative")
    if n_iter <= 0:
        raise ValueError("n_iter must be positive")
    column_sums = matrix.sum(axis=0)
    if np.any(column_sums <= 0):
        raise ValueError("every truth bin must have non-zero response acceptance")
    probability = matrix / column_sums
    estimate = (
        np.ones(matrix.shape[1], dtype=float)
        if prior is None
        else np.asarray(prior, dtype=float).reshape(-1).copy()
    )
    if estimate.size != matrix.shape[1] or np.any(estimate < 0):
        raise ValueError("prior must be non-negative and match the truth-bin count")
    if estimate.sum() == 0:
        raise ValueError("prior must have positive total weight")

    for _ in range(n_iter):
        expected = probability @ estimate
        ratio = np.divide(data, expected, out=np.zeros_like(data), where=expected > 0)
        estimate *= probability.T @ ratio
    return estimate


def omnifold_deconvolution(
    observed: np.ndarray,
    response: np.ndarray,
    prior: np.ndarray | None = None,
    n_iter: int = 4,
) -> np.ndarray:
    """Alias for the unbinned-inspired iterative deconvolution routine."""
    return omnifold_unfold(observed, response, prior=prior, n_iter=n_iter)


def omnifold_unbinned(
    observed_reco: np.ndarray,
    simulated_reco: np.ndarray,
    simulated_truth: np.ndarray,
    n_iter: int = 4,
    bandwidth: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return event-level truth values and iterative OmniFold weights.

    A Gaussian kernel density ratio reweights simulated reconstructed events
    toward the observed sample; the same per-event weights are applied to their
    paired truth values. Inputs may be one-dimensional samples or feature rows.
    """
    from sklearn.neighbors import KernelDensity

    data = np.asarray(observed_reco, dtype=float)
    reco = np.asarray(simulated_reco, dtype=float)
    truth_values = np.asarray(simulated_truth)
    truth = truth_values
    if data.ndim == 1:
        data = data[:, None]
    if reco.ndim == 1:
        reco = reco[:, None]
    if truth.ndim == 1:
        truth = truth[:, None]
    if data.ndim != 2 or reco.ndim != 2 or truth.ndim != 2:
        raise ValueError("observed_reco, simulated_reco, and simulated_truth must be 1D or 2D")
    if reco.shape != truth.shape or data.shape[1] != reco.shape[1]:
        raise ValueError("reco and truth events must pair and share feature dimensions")
    if data.shape[0] == 0 or reco.shape[0] == 0:
        raise ValueError("observed and simulated samples must be non-empty")
    if not np.all(np.isfinite(data)) or not np.all(np.isfinite(reco)):
        raise ValueError("reconstructed samples must contain only finite values")
    if n_iter <= 0:
        raise ValueError("n_iter must be positive")
    if bandwidth is None:
        scale = np.mean(np.std(np.concatenate((data, reco), axis=0), axis=0))
        bandwidth = max(float(scale) * reco.shape[1] ** 0.5 * reco.shape[0] ** (-0.2), 1e-3)
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")

    data_density = KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(data)
    weights = np.ones(reco.shape[0], dtype=float)
    for _ in range(n_iter):
        simulated_density = KernelDensity(
            kernel="gaussian", bandwidth=bandwidth
        ).fit(reco, sample_weight=weights)
        log_ratio = data_density.score_samples(reco) - simulated_density.score_samples(reco)
        weights *= np.exp(np.clip(log_ratio, -30.0, 30.0))
        weights /= np.mean(weights)
    return truth_values, weights
