"""Synthetic and CSV-backed detector pulse data interfaces."""

from pathlib import Path

import numpy as np


def _rise_decay(t: np.ndarray, tau_decay: float, tau_rise: float) -> np.ndarray:
    """Unit-area exponential decay convolved with a finite exponential rise."""
    pulse = np.zeros_like(t, dtype=float)
    active = t >= 0
    pulse[active] = (
        np.exp(-t[active] / tau_decay) - np.exp(-t[active] / tau_rise)
    ) / (tau_decay - tau_rise)
    return pulse


def generate_track_b_pulses(
    n_events: int = 4000,
    d_steps: int = 200,
    dt_ns: float = 2.0,
    snr: float = 5.0,
    jitter_std_ns: float = 4.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    """Generate synthetic gamma/neutron waveforms with timing jitter and noise."""
    if n_events <= 0 or d_steps <= 0:
        raise ValueError("n_events and d_steps must be positive")
    if dt_ns <= 0 or snr <= 0 or jitter_std_ns < 0:
        raise ValueError("dt_ns and snr must be positive and jitter_std_ns non-negative")

    rng = np.random.default_rng(seed)
    y = np.arange(n_events, dtype=np.int64) % 2
    rng.shuffle(y)
    energy = rng.uniform(0.5, 2.0, size=n_events)
    t0 = rng.normal(40.0, jitter_std_ns, size=n_events)
    theta = np.where(
        y == 0,
        rng.normal(0.10, 0.02, size=n_events),
        rng.normal(0.35, 0.03, size=n_events),
    )
    theta = np.clip(theta, 0.0, 1.0)
    t_grid = np.arange(d_steps, dtype=float) * dt_ns
    relative_t = t_grid[None, :] - t0[:, None]

    fast = _rise_decay(relative_t, tau_decay=4.0, tau_rise=2.0)
    slow = _rise_decay(relative_t, tau_decay=45.0, tau_rise=2.0)
    waveforms = energy[:, None] * (
        (1.0 - theta[:, None]) * fast + theta[:, None] * slow
    )
    noise_std = 1.0 / snr
    waveforms += rng.normal(0.0, noise_std, size=waveforms.shape)
    meta = {
        "E": energy,
        "t0": t0,
        "theta": theta,
        "t_grid": t_grid,
        "noise_std": noise_std,
    }
    return waveforms.astype(np.float32), y.astype(np.int64), meta


def _load_pulse_csv(path: Path) -> np.ndarray:
    """Load a numeric pulse matrix from a comma-separated file."""
    try:
        values = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    except ValueError:
        values = np.loadtxt(
            path, delimiter=",", dtype=np.float32, ndmin=2, skiprows=1
        )
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"{path} does not contain a non-empty pulse matrix")
    return values


def load_track_a_compass(
    csv_dir: str | Path = "data/raw",
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray | float]]:
    """Load Track A pulse CSVs, or fall back to the synthetic Track B sample."""
    directory = Path(csv_dir)
    neutron_path = directory / "neutron_pulses.csv"
    gamma_path = directory / "gamma_pulses.csv"
    if not neutron_path.is_file() or not gamma_path.is_file():
        print(
            f"Track A CSVs not found in {directory}; "
            "falling back to generated Track B pulses."
        )
        return generate_track_b_pulses()

    neutron = _load_pulse_csv(neutron_path)
    gamma = _load_pulse_csv(gamma_path)
    if neutron.shape[1] != gamma.shape[1]:
        raise ValueError("neutron and gamma pulse CSVs must have equal column counts")
    X = np.concatenate((gamma, neutron), axis=0).astype(np.float32, copy=False)
    y = np.concatenate(
        (np.zeros(len(gamma), dtype=np.int64), np.ones(len(neutron), dtype=np.int64))
    )
    meta: dict[str, np.ndarray | float] = {
        "E": np.full(len(X), np.nan),
        "t0": np.full(len(X), np.nan),
        "theta": np.full(len(X), np.nan),
        "t_grid": np.arange(X.shape[1], dtype=float),
        "noise_std": float("nan"),
    }
    return X, y, meta
