"""Classical PSD baselines and jitter-aware PCA utilities."""

import numpy as np
from sklearn.decomposition import PCA


def compute_q_ratio(X: np.ndarray, t_cut: int) -> np.ndarray:
    """Return tail charge divided by total charge for each pulse."""
    pulses = np.asarray(X, dtype=float)
    if pulses.ndim != 2:
        raise ValueError("X must have shape (n_events, n_samples)")
    if not 0 < t_cut < pulses.shape[1]:
        raise ValueError("t_cut must be an interior sample index")
    total = np.sum(pulses, axis=1)
    if np.any(np.isclose(total, 0.0)):
        raise ValueError("pulse total charge must be non-zero")
    return np.sum(pulses[:, t_cut:], axis=1) / total


def jitter_pca_analysis(
    X: np.ndarray, n_components: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA and return its scores/eigenvalues and first two mean-pulse modes.

    For small arrival-time shifts, a pulse is approximated by
    ``s(t-t0) ~= s(t) - t0*s'(t) + t0**2*s''(t)/2``.
    """
    pulses = np.asarray(X, dtype=float)
    if pulses.ndim != 2 or pulses.shape[0] < 2:
        raise ValueError("X must contain at least two 1D pulses")
    n_components = min(n_components, pulses.shape[0], pulses.shape[1])
    model = PCA(n_components=n_components)
    scores = model.fit_transform(pulses)
    mean_pulse = np.mean(pulses, axis=0)
    first_mode = np.gradient(mean_pulse)
    second_mode = np.gradient(first_mode)
    return scores, model.explained_variance_, first_mode, second_mode


def bbp_snr_threshold(n_samples: int, n_features: int) -> float:
    """Return the requested Marchenko-Pastur/BBP critical SNR (D/N)^(1/4)."""
    if n_samples <= 0 or n_features <= 0:
        raise ValueError("n_samples and n_features must be positive")
    return float((n_features / n_samples) ** 0.25)
