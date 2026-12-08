"""Generate Artyom's baseline features, figures, and the Vlad handoff archive."""

import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src.artyom.baselines import (
    bbp_snr_threshold,
    compute_q_ratio,
    jitter_pca_analysis,
)
from src.artyom.nn1_beta_vae import PulseVAE, cluster_latents
from src.artyom.nn1_beta_vae import beta_vae_loss
from src.artyom.nn2_pulse_cnn import PulseCNN
from src.artyom.nn3_infonce import InfoNCE, info_nce_loss
from src.shared.data import DEFAULT_SEED, load_mjd_subset, set_global_seed


def _train_models(
    X: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    seed: int,
) -> tuple[PulseVAE, PulseCNN, InfoNCE]:
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    training_labels = y[train_indices]
    classes = np.unique(training_labels)
    per_class = max(1, 512 // len(classes))
    selected = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(training_labels == label),
                size=min(per_class, np.sum(training_labels == label)),
                replace=False,
            )
            for label in classes
        ]
    )
    pulses = torch.from_numpy(X[train_indices[selected]])
    labels = torch.from_numpy(training_labels[selected]).long()
    val_indices = val_indices[: min(len(val_indices), 128)]
    val_pulses = torch.from_numpy(X[val_indices])
    val_labels = torch.from_numpy(y[val_indices]).long()
    vae = PulseVAE(input_length=X.shape[1])
    cnn = PulseCNN()
    infonce = InfoNCE()
    vae_optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    cnn_optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    infonce_optimizer = torch.optim.Adam(infonce.parameters(), lr=1e-3)
    best_states = {
        "vae": copy.deepcopy(vae.state_dict()),
        "cnn": copy.deepcopy(cnn.state_dict()),
        "infonce": copy.deepcopy(infonce.state_dict()),
    }
    best_losses = {"vae": float("inf"), "cnn": float("inf"), "infonce": float("inf")}

    for _ in range(2):
        vae.train()
        cnn.train()
        infonce.train()
        order = torch.randperm(len(pulses))
        for indices in order.split(128):
            batch = pulses[indices]
            vae_optimizer.zero_grad()
            reconstruction, mu, logvar = vae(batch)
            beta_vae_loss(reconstruction, batch, mu, logvar, beta=0.1).backward()
            vae_optimizer.step()

            cnn_optimizer.zero_grad()
            nn.functional.cross_entropy(cnn(batch), labels[indices]).backward()
            cnn_optimizer.step()

            if len(batch) >= 2:
                infonce_optimizer.zero_grad()
                view_a = InfoNCE.augment(batch)
                view_b = InfoNCE.augment(batch)
                info_nce_loss(infonce, view_a, view_b).backward()
                infonce_optimizer.step()
        vae.eval()
        cnn.eval()
        infonce.eval()
        with torch.no_grad():
            reconstruction, mu, logvar = vae(val_pulses)
            val_loss = beta_vae_loss(
                reconstruction, val_pulses, mu, logvar, beta=0.1
            )
            if val_loss.item() < best_losses["vae"]:
                best_losses["vae"] = val_loss.item()
                best_states["vae"] = copy.deepcopy(vae.state_dict())

            val_loss = nn.functional.cross_entropy(cnn(val_pulses), val_labels)
            if val_loss.item() < best_losses["cnn"]:
                best_losses["cnn"] = val_loss.item()
                best_states["cnn"] = copy.deepcopy(cnn.state_dict())

            if len(val_pulses) >= 2:
                view_a = InfoNCE.augment(val_pulses)
                view_b = InfoNCE.augment(val_pulses)
                val_loss = info_nce_loss(infonce, view_a, view_b)
                if val_loss.item() < best_losses["infonce"]:
                    best_losses["infonce"] = val_loss.item()
                    best_states["infonce"] = copy.deepcopy(infonce.state_dict())
    vae.load_state_dict(best_states["vae"])
    cnn.load_state_dict(best_states["cnn"])
    infonce.load_state_dict(best_states["infonce"])
    return vae.eval(), cnn.eval(), infonce.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-path", default="data/raw/mjd_complete_subset.npz")
    parser.add_argument("--n-events", type=int, default=10000)
    parser.add_argument("--target-label", default="y_low_avse")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    set_global_seed(args.seed)
    torch.set_num_threads(1)

    X, y, meta, splits = load_mjd_subset(
        args.npz_path,
        n_events=args.n_events,
        target_label=args.target_label,
        seed=args.seed,
    )
    train_indices = splits["train"]
    val_indices = splits["val"]
    test_indices = splits["test"]
    z_qratio = compute_q_ratio(X, t_cut=X.shape[1] // 2)
    z_pca, eigenvalues, _, _ = jitter_pca_analysis(
        X, train_indices=train_indices, n_components=3
    )
    lambda_max = float(eigenvalues[0])

    pulses = torch.from_numpy(X)
    vae, cnn, infonce = _train_models(
        X, y, train_indices, val_indices, args.seed
    )
    with torch.no_grad():
        _, z_vae, _ = vae(pulses)
        z_cnn = cnn(pulses, return_embedding=True)
        z_infonce = infonce(pulses, return_embedding=True)
        test_pulses = pulses[test_indices]
        test_labels = torch.from_numpy(y[test_indices]).long()
        reconstruction, mu, logvar = vae(test_pulses)
        test_vae_loss = beta_vae_loss(
            reconstruction, test_pulses, mu, logvar, beta=0.1
        )
        test_cnn_logits = cnn(test_pulses)
        test_cnn_loss = nn.functional.cross_entropy(test_cnn_logits, test_labels)
        test_cnn_accuracy = (
            test_cnn_logits.argmax(dim=1) == test_labels
        ).float().mean()
        test_infonce_pulses = test_pulses[:128]
        test_views = (
            InfoNCE.augment(test_infonce_pulses),
            InfoNCE.augment(test_infonce_pulses),
        )
        test_infonce_loss = info_nce_loss(infonce, *test_views)
    z_vae = z_vae.numpy()
    z_cnn = z_cnn.numpy()
    z_infonce = z_infonce.numpy()
    cluster_latents(z_vae[train_indices])

    figures = Path("figures")
    outputs = Path("data/exported_features")
    figures.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color in ((0, "tab:blue"), (1, "tab:orange")):
        rows = test_indices[y[test_indices] == label][:12]
        axes[0].plot(np.arange(X.shape[1]), X[rows].T, color=color, alpha=0.25)
        axes[1].hist(
            z_qratio[test_indices][y[test_indices] == label],
            bins=40,
            density=True,
            alpha=0.5,
            color=color,
            label=f"label {label}",
        )
    axes[0].set(title="Figure 1: Example waveforms", xlabel="Sample", ylabel="Amplitude")
    axes[1].set(title="Tail-to-total baseline", xlabel="Q ratio", ylabel="Density")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure1_baselines.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color in ((0, "tab:blue"), (1, "tab:orange")):
        selected = test_indices[y[test_indices] == label]
        axes[0].scatter(
            z_pca[selected, 0],
            z_pca[selected, 1],
            s=8,
            alpha=0.4,
            color=color,
            label=f"label {label}",
        )
        axes[1].plot(
            np.arange(1, len(eigenvalues) + 1),
            eigenvalues,
            "o-",
            color=color,
            label=f"label {label}",
        )
    axes[0].set(title="Figure 2: PCA scores", xlabel="PC 1", ylabel="PC 2")
    axes[0].legend()
    axes[1].axhline(lambda_max, color="black", linestyle="--", label="largest eigenvalue")
    axes[1].set(title=f"Eigenvalues (BBP SNRc={bbp_snr_threshold(len(X), X.shape[1]):.2f})",
                xlabel="Component", ylabel="Variance")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure2_pca.png", dpi=150)
    plt.close(fig)

    np.savez_compressed(
        outputs / "artyom_outputs.npz",
        X=X,
        y=y,
        z_qratio=z_qratio,
        z_pca=z_pca,
        lambda_max=lambda_max,
        z_vae=z_vae,
        z_cnn=z_cnn,
        z_infonce=z_infonce,
        event_id=meta["event_id"],
        idx_train=train_indices,
        idx_val=val_indices,
        idx_test=test_indices,
        E=meta["E"],
        t0=meta["t0"],
        theta=meta["theta"],
        theta_dcr=meta["theta_dcr"],
        detector=meta["detector"],
        snr_physical=meta["snr_physical"],
        drift_time_ns=meta["drift_time_ns"],
        t_grid=meta["t_grid"],
        target_label=np.asarray(args.target_label),
        seed=np.asarray(args.seed, dtype=np.int64),
        test_vae_loss=np.asarray(float(test_vae_loss)),
        test_cnn_loss=np.asarray(float(test_cnn_loss)),
        test_cnn_accuracy=np.asarray(float(test_cnn_accuracy)),
        test_infonce_loss=np.asarray(float(test_infonce_loss)),
    )


if __name__ == "__main__":
    main()
