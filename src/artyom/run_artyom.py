"""Generate Artyom's baseline features, figures, and the Vlad handoff archive."""

import argparse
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
from src.artyom.nn2_pulse_cnn import PulseCNN
from src.artyom.nn3_infonce import InfoNCE, info_nce_loss
from src.shared.data import generate_track_b_pulses, load_track_a_compass
from src.artyom.nn1_beta_vae import beta_vae_loss


def _train_models(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[PulseVAE, PulseCNN, InfoNCE]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = max(1, 512 // len(classes))
    selected = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == label), size=min(per_class, np.sum(y == label)),
                       replace=False)
            for label in classes
        ]
    )
    pulses = torch.from_numpy(X[selected])
    labels = torch.from_numpy(y[selected]).long()
    vae = PulseVAE(input_length=X.shape[1])
    cnn = PulseCNN()
    infonce = InfoNCE()
    vae_optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    cnn_optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    infonce_optimizer = torch.optim.Adam(infonce.parameters(), lr=1e-3)

    for _ in range(2):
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
    return vae.eval(), cnn.eval(), infonce.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-events", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    csv_dir = Path("data/raw")
    if (csv_dir / "neutron_pulses.csv").is_file() and (
        csv_dir / "gamma_pulses.csv"
    ).is_file():
        X, y, _ = load_track_a_compass(csv_dir)
    else:
        X, y, _ = generate_track_b_pulses(n_events=args.n_events, seed=args.seed)
    z_qratio = compute_q_ratio(X, t_cut=X.shape[1] // 2)
    z_pca, eigenvalues, _, _ = jitter_pca_analysis(X, n_components=3)
    lambda_max = float(eigenvalues[0])

    pulses = torch.from_numpy(X)
    vae, cnn, infonce = _train_models(X, y, args.seed)
    with torch.no_grad():
        _, z_vae, _ = vae(pulses)
        z_cnn = cnn(pulses, return_embedding=True)
        z_infonce = infonce(pulses, return_embedding=True)
    z_vae = z_vae.numpy()
    z_cnn = z_cnn.numpy()
    z_infonce = z_infonce.numpy()
    cluster_latents(z_vae)

    figures = Path("figures")
    outputs = Path("data/exported_features")
    figures.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color, name in ((0, "tab:blue", "gamma"), (1, "tab:orange", "neutron")):
        rows = np.flatnonzero(y == label)[:12]
        axes[0].plot(np.arange(X.shape[1]), X[rows].T, color=color, alpha=0.25)
        axes[1].hist(z_qratio[y == label], bins=40, density=True, alpha=0.5,
                     color=color, label=name)
    axes[0].set(title="Figure 1: Example waveforms", xlabel="Sample", ylabel="Amplitude")
    axes[1].set(title="Tail-to-total baseline", xlabel="Q ratio", ylabel="Density")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure1_baselines.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, color, name in ((0, "tab:blue", "gamma"), (1, "tab:orange", "neutron")):
        selected = y == label
        axes[0].scatter(z_pca[selected, 0], z_pca[selected, 1], s=8, alpha=0.4,
                        color=color, label=name)
        axes[1].plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, "o-", color=color,
                     label=name)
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
    )


if __name__ == "__main__":
    main()
