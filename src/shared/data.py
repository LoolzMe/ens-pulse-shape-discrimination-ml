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


# I guess we will not use it for now, but it is a good example of how to generate synthetic data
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

# didn't use after all, but leaving it here for now in case we want to use it later :)
def load_track_a_majorana(
    hdf5_path: str = "data/raw/MJD_Train_0.hdf5",
    n_events: int = 5000,
    window_size: int = 256,
    pre_trigger: int = 48,
    use_current_pulse: bool = True,
    target_label: str = "psd_label_low_avse",
):
    """
    Loads Majorana Demonstrator HPGe waveforms from an HDF5 chunk (Zenodo 8257027).
    Subtracts pre-trigger baseline, crops a window around tp0, and optionally
    converts integrated charge Q(t) to current pulse I(t) = dQ/dt.
    """
    import os
    import h5py
    import numpy as np

    if not os.path.exists(hdf5_path):
        print(f"{hdf5_path} not found. Falling back to Track B synthetic generator.")
        return generate_track_b_pulses(n_events=n_events, d_steps=window_size)

    with h5py.File(hdf5_path, "r") as f:
        # Read a slice of events so loading takes < 1 second
        n_read = min(n_events * 2, f["raw_waveform"].shape[0])
        raw_wf = f["raw_waveform"][:n_read].astype(np.float32)
        tp0 = f["tp0"][:n_read].astype(np.int64)
        energy = f["energy_label"][:n_read].astype(np.float32)

        if target_label == "clean_all":
            y_all = (
                (f["psd_label_low_avse"][:n_read] == 1)
                & (f["psd_label_high_avse"][:n_read] == 1)
                & (f["psd_label_dcr"][:n_read] == 1)
                & (f["psd_label_lq"][:n_read] == 1)
            ).astype(np.int64)
        else:
            y_all = f[target_label][:n_read].astype(np.int64)

    X_list, y_list, E_list, tp0_list, avse_list = [], [], [], [], []
    seq_len = raw_wf.shape[1]

    for i in range(n_read):
        t0_idx = int(tp0[i])
        start = t0_idx - pre_trigger
        end = start + window_size + (1 if use_current_pulse else 0)
        if start < 500 or end >= seq_len:
            continue

        wf = raw_wf[i]
        # 1. Subtract pre-trigger baseline mean
        baseline = np.mean(wf[:400])
        wf_corr = wf - baseline
        max_height = np.max(wf_corr[start:end])
        if max_height <= 10.0:
            continue

        # 2. Crop around tp0 and normalize height
        cropped_q = wf_corr[start:end] / max_height

        # 3. Convert charge Q(t) to current pulse I(t) = dQ/dt if requested
        if use_current_pulse:
            pulse = np.diff(cropped_q)
        else:
            pulse = cropped_q[:window_size]

        avse_proxy = float(np.max(np.diff(cropped_q)))

        X_list.append(pulse)
        y_list.append(y_all[i])
        E_list.append(energy[i])
        tp0_list.append(t0_idx)
        avse_list.append(avse_proxy)

        if len(X_list) >= n_events:
            break

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    meta = {
        "E": np.array(E_list, dtype=np.float32),
        "t0": np.array(tp0_list, dtype=np.float32),
        "theta": np.array(avse_list, dtype=np.float32),  # Continuous A/E proxy
        "t_grid": np.arange(window_size, dtype=np.float32) * 10.0,  # 10 ns steps
    }
    return X, y, meta


def load_mjd_subset(
    npz_path: str | Path = "data/raw/mjd_complete_subset.npz",
    n_events: int = 10000,
    align_t50: bool = True,
    jitter_std_ns: float = 0.0,
    extra_noise_std: float = 0.0,
    use_current: bool = True,
    shaping_steps: int = 6,
    target_label: str = "y_low_avse",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load a reduced Majorana Demonstrator dataset from an NPZ archive."""
    if n_events <= 0:
        raise ValueError("n_events must be positive")
    if jitter_std_ns < 0 or extra_noise_std < 0:
        raise ValueError("jitter_std_ns and extra_noise_std must be non-negative")
    if use_current and shaping_steps <= 0:
        raise ValueError("shaping_steps must be positive when use_current is True")

    supported_labels = {"y_low_avse", "y_high_avse", "y_dcr", "y_lq", "y_clean"}
    if target_label not in supported_labels:
        raise ValueError(
            f"target_label must be one of {sorted(supported_labels)}, "
            f"got {target_label!r}"
        )

    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at {path}")

    with np.load(path) as data:
        q_buf = data["X_charge"].astype(np.float32)
        y_all = data[target_label].astype(np.int64)
        energy_all = data["E"].astype(np.float32)
        t0_all = data["t0"].astype(np.float32)
        detector_all = data["detector"].astype(np.int16)
        dcr_all = data["theta_dcr_slope"].astype(np.float32)
        baseline_std_all = data["baseline_std"].astype(np.float32)
        pulse_height_all = data["pulse_height"].astype(np.float32)
        theta_avse_all = (
            data["theta_avse"].astype(np.float32) if not use_current else None
        )

    if q_buf.ndim != 2:
        raise ValueError("X_charge must be a 2D array of waveforms")
    if q_buf.shape[1] == 0:
        raise ValueError("X_charge waveforms must contain samples")

    rng = np.random.default_rng(seed)
    sub_win = 200
    half_pre = 60
    offset = shaping_steps if use_current else 0
    jitter_samples = jitter_std_ns / 10.0
    x_list: list[np.ndarray] = []
    valid_indices: list[int] = []
    drift_times_ns: list[float] = []

    for i, q in enumerate(q_buf):
        crossings = np.flatnonzero(q >= 0.50)
        if crossings.size == 0:
            continue
        t50_idx = int(crossings[0])

        center_idx = t50_idx if align_t50 else 125
        if jitter_samples > 0:
            center_idx += int(np.round(rng.normal(0.0, jitter_samples)))

        start = center_idx - half_pre
        end = start + sub_win + offset
        if start < 0 or end > q_buf.shape[1]:
            continue

        q_slice = q[start:end]
        if use_current:
            waveform = q_slice[offset:] - q_slice[:-offset]
        else:
            waveform = q_slice[:sub_win]

        x_list.append(waveform)
        valid_indices.append(i)
        drift_times_ns.append((t50_idx - 64) * 10.0)
        if len(x_list) >= n_events:
            break

    X = np.asarray(x_list, dtype=np.float32).reshape(-1, sub_win)
    if extra_noise_std > 0:
        X += rng.normal(0.0, extra_noise_std, size=X.shape).astype(np.float32)

    indices = np.asarray(valid_indices, dtype=np.intp)
    y = y_all[indices]
    theta_avse = (
        np.max(X, axis=1) if use_current else theta_avse_all[indices]
    )
    meta = {
        "E": energy_all[indices],
        "t0": t0_all[indices],
        "drift_time_ns": np.asarray(drift_times_ns, dtype=np.float32),
        "theta": theta_avse.astype(np.float32),
        "theta_dcr": dcr_all[indices],
        "detector": detector_all[indices],
        "snr_physical": (
            pulse_height_all[indices] / (baseline_std_all[indices] + 1e-6)
        ).astype(np.float32),
        "t_grid": (np.arange(sub_win, dtype=np.float32) - half_pre) * 10.0,
    }
    return X, y, meta