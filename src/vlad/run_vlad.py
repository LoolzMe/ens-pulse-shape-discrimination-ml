"""Run Vlad's inference and generative-model demonstrations."""

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.decomposition import PCA

from src.artyom.baselines import compute_q_ratio
from src.artyom.nn1_beta_vae import PulseVAE, beta_vae_loss
from src.shared.data import (
    DEFAULT_SEED,
    load_mjd_subset,
    set_global_seed,
    verify_alignment,
)
from src.vlad.gatti_and_em import gatti_filter, omnifold_unbinned
from src.vlad.nn4_score_bnn import (
    LikelihoodRatioMLP,
    diagonal_fisher,
    fisher_information_audit,
    laplace_predictive_variance,
    obd_prune,
)
from src.vlad.nn5_diffusion import (
    PulseScoreNet,
    diffusion_noise_scale,
    reverse_diffusion_clone,
    speciation_time,
)
from src.vlad.nn6_realnvp import RealNVP, make_double_pulse


def _fit_classifier(
    model: LikelihoodRatioMLP,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
) -> LikelihoodRatioMLP:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_indices_tensor = torch.as_tensor(train_indices, dtype=torch.long)
    val_indices_tensor = torch.as_tensor(val_indices[:128], dtype=torch.long)
    training_labels = labels[train_indices_tensor]
    classes = torch.unique(training_labels)
    per_class = max(1, 512 // len(classes))
    selected = torch.cat(
        [
            torch.nonzero(training_labels == label, as_tuple=False).reshape(-1)[
                torch.randperm(int((training_labels == label).sum()))[:per_class]
            ]
            for label in classes
        ]
    )
    training_inputs = inputs[train_indices_tensor[selected]]
    training_labels = training_labels[selected]
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(2):
        model.train()
        order = torch.randperm(len(training_inputs))
        for indices in order.split(128):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                model(training_inputs[indices]), training_labels[indices]
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = F.binary_cross_entropy_with_logits(
                model(inputs[val_indices_tensor]), labels[val_indices_tensor]
            )
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _fit_score_network(
    model: PulseScoreNet,
    pulses: torch.Tensor,
    labels: torch.Tensor,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
) -> PulseScoreNet:
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    train_indices_tensor = torch.as_tensor(train_indices, dtype=torch.long)
    val_indices_tensor = torch.as_tensor(val_indices[:128], dtype=torch.long)
    training_labels = labels[train_indices_tensor]
    classes = torch.unique(training_labels)
    per_class = max(1, 512 // len(classes))
    selected = torch.cat(
        [
            torch.nonzero(training_labels == label, as_tuple=False).reshape(-1)[
                torch.randperm(int((training_labels == label).sum()))[:per_class]
            ]
            for label in classes
        ]
    )
    training_pulses = pulses[train_indices_tensor[selected]]
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(2):
        model.train()
        order = torch.randperm(len(training_pulses))
        for indices in order.split(128):
            clean = training_pulses[indices]
            time = torch.rand(len(indices))
            noise_scale = diffusion_noise_scale(time)[:, None]
            noise = torch.randn_like(clean)
            noisy = clean + noise_scale * noise
            target_score = -noise / noise_scale
            optimizer.zero_grad()
            loss = F.mse_loss(model(noisy, time), target_score)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            clean = pulses[val_indices_tensor]
            time = torch.rand(len(clean))
            noise_scale = diffusion_noise_scale(time)[:, None]
            noise = torch.randn_like(clean)
            val_loss = F.mse_loss(
                model(clean + noise_scale * noise, time), -noise / noise_scale
            )
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


def _fit_flow(
    model: RealNVP,
    context: torch.Tensor,
    parameters: torch.Tensor,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
) -> RealNVP:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_indices_tensor = torch.as_tensor(train_indices[:512], dtype=torch.long)
    val_indices_tensor = torch.as_tensor(val_indices[:128], dtype=torch.long)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(2):
        order = torch.randperm(len(train_indices_tensor))
        for indices in order.split(128):
            batch_indices = train_indices_tensor[indices]
            optimizer.zero_grad()
            loss = -model.log_prob(
                parameters[batch_indices], context[batch_indices]
            ).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = -model.log_prob(
                parameters[val_indices_tensor], context[val_indices_tensor]
            ).mean()
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
        model.train()
    model.load_state_dict(best_state)
    return model.eval()


def _fit_fallback_autoencoder(
    X: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    seed: int,
) -> np.ndarray:
    set_global_seed(seed)
    model = PulseVAE(input_length=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    training = torch.from_numpy(X[train_indices[:512]])
    validation = torch.from_numpy(X[val_indices[:128]])
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(2):
        model.train()
        order = torch.randperm(len(training))
        for indices in order.split(128):
            batch = training[indices]
            optimizer.zero_grad()
            reconstruction, mu, logvar = model(batch)
            beta_vae_loss(
                reconstruction, batch, mu, logvar, beta=0.1
            ).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            reconstruction, mu, logvar = model(validation)
            val_loss = beta_vae_loss(
                reconstruction, validation, mu, logvar, beta=0.1
            )
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X))[1].numpy()


def load_or_fallback_artyom_features(
    path: Path = Path("data/exported_features/artyom_outputs.npz"),
    npz_path: Path = Path("data/raw/mjd_complete_subset.npz"),
    seed: int = DEFAULT_SEED,
) -> dict[str, np.ndarray]:
    set_global_seed(seed)
    if path.is_file():
        with np.load(path) as archive:
            features = {key: archive[key] for key in archive.files}
        required = {
            "X",
            "y",
            "z_qratio",
            "z_pca",
            "lambda_max",
            "z_vae",
            "z_cnn",
            "z_infonce",
            "event_id",
            "idx_train",
            "idx_val",
            "idx_test",
            "E",
            "theta",
        }
        missing = required.difference(features)
        if missing:
            raise ValueError(
                f"{path} is missing required handoff fields: {sorted(missing)}"
            )
        target_label = str(features.get("target_label", np.asarray("y_low_avse")).item())
        n_events = len(features["event_id"])
        X_ref, y_ref, meta_ref, splits_ref = load_mjd_subset(
            npz_path,
            n_events=n_events,
            target_label=target_label,
            seed=seed,
        )
        splits_handoff = {
            "train": features["idx_train"],
            "val": features["idx_val"],
            "test": features["idx_test"],
        }
        verify_alignment(
            meta_ref,
            splits_ref,
            {"event_id": features["event_id"]},
            splits_handoff,
        )
        if (
            features["X"].shape != X_ref.shape
            or features["y"].dtype != y_ref.dtype
            or not np.array_equal(features["y"], y_ref)
        ):
            raise ValueError("The Artyom handoff rows do not match the Majorana loader")
        return features

    X, y, meta, splits = load_mjd_subset(npz_path, seed=seed)
    train_indices = splits["train"]
    val_indices = splits["val"]
    pca = PCA(n_components=min(3, len(train_indices), X.shape[1]), random_state=seed)
    pca.fit(X[train_indices])
    z_pca = pca.transform(X)
    z_vae = _fit_fallback_autoencoder(X, train_indices, val_indices, seed)
    z_raw = X[:, :: max(1, X.shape[1] // 32)][:, :32]
    _, _, meta_check, splits_check = load_mjd_subset(
        npz_path, n_events=len(X), seed=seed
    )
    verify_alignment(meta, splits, meta_check, splits_check)
    return {
        "X": X,
        "y": y,
        "z_qratio": compute_q_ratio(X, t_cut=X.shape[1] // 2),
        "z_pca": z_pca,
        "lambda_max": np.asarray(pca.explained_variance_[0]),
        "z_vae": z_vae,
        "z_cnn": z_raw,
        "z_infonce": z_raw.copy(),
        "event_id": meta["event_id"],
        "idx_train": splits["train"],
        "idx_val": splits["val"],
        "idx_test": splits["test"],
        "E": meta["E"],
        "theta": meta["theta"],
        "target_label": np.asarray("y_low_avse"),
    }


def main() -> None:
    set_global_seed(DEFAULT_SEED)
    torch.set_num_threads(1)
    features = load_or_fallback_artyom_features()
    X = np.asarray(features["X"], dtype=np.float32)
    y = np.asarray(features["y"], dtype=np.int64)
    z_qratio = np.asarray(features["z_qratio"]).reshape(-1)
    lambda_max = float(np.asarray(features["lambda_max"]).item())
    train_indices = np.asarray(features["idx_train"], dtype=np.int64)
    val_indices = np.asarray(features["idx_val"], dtype=np.int64)
    test_indices = np.asarray(features["idx_test"], dtype=np.int64)

    train_y = y[train_indices]
    if not np.any(train_y == 0) or not np.any(train_y == 1):
        raise ValueError("Gatti filtering requires both target-label classes in training")
    means = np.stack(
        (
            X[train_indices[train_y == 1]].mean(axis=0),
            X[train_indices[train_y == 0]].mean(axis=0),
        )
    )
    baseline = X[train_indices, : max(1, X.shape[1] // 10)]
    noise_variance = max(float(np.var(baseline)), 1e-6)
    weights = gatti_filter(means[0], means[1], noise_variance)
    gatti_scores = X @ weights
    train_scores = gatti_scores[train_indices]
    simulated_reco = train_scores + np.random.default_rng(DEFAULT_SEED).normal(
        0, 0.1, len(train_scores)
    )
    unfolded_truth, unfolded_weights = omnifold_unbinned(
        train_scores, simulated_reco, train_scores, n_iter=2
    )

    input_features = np.column_stack((z_qratio, np.asarray(features["z_pca"])[:, :2]))
    inputs = torch.from_numpy(input_features.astype(np.float32))
    labels = torch.from_numpy(y.astype(np.float32))
    classifier = LikelihoodRatioMLP(inputs.shape[1])
    classifier = _fit_classifier(
        classifier, inputs, labels, train_indices, val_indices
    )
    fisher = diagonal_fisher(
        classifier, inputs[train_indices], labels[train_indices]
    )
    obd_prune(classifier, fisher, fraction=0.25)
    logits = classifier(inputs[test_indices])
    audit = fisher_information_audit(
        classifier,
        {
            "qratio_pca": inputs[test_indices],
            "vae": torch.from_numpy(
                np.asarray(features["z_vae"][test_indices, :3], dtype=np.float32)
            ),
            "cnn": torch.from_numpy(
                np.asarray(features["z_cnn"][test_indices, :3], dtype=np.float32)
            ),
        },
    )
    variance_estimate = laplace_predictive_variance(
        classifier, inputs[test_indices[:64]], fisher
    )

    all_pulses = torch.from_numpy(X)
    pulse_tensor = all_pulses[test_indices[:64]]
    score_net = _fit_score_network(
        PulseScoreNet(),
        all_pulses,
        torch.from_numpy(y),
        train_indices,
        val_indices,
    )
    clones = reverse_diffusion_clone(score_net, pulse_tensor[:8], n_steps=8)
    transition = speciation_time(max(lambda_max, 1e-12))

    context = make_double_pulse(all_pulses)
    parameters = np.column_stack(
        (
            np.asarray(features["E"], dtype=np.float32),
            np.asarray(features["theta"], dtype=np.float32),
        )
    )
    parameter_mean = parameters[train_indices].mean(axis=0)
    parameter_scale = parameters[train_indices].std(axis=0)
    parameter_scale[parameter_scale == 0] = 1.0
    parameters = torch.from_numpy(
        ((parameters - parameter_mean) / parameter_scale).astype(np.float32)
    )
    flow = _fit_flow(
        RealNVP(context_dim=context.shape[1]),
        context,
        parameters,
        train_indices,
        val_indices,
    )
    with torch.no_grad():
        posterior = flow.sample(context[test_indices[:64]], n_samples=4).numpy()

    figures = Path("figures")
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(weights, color="tab:purple")
    axes[0].set(title="Figure 3: Gatti optimal filter", xlabel="Sample", ylabel="Weight")
    for label, color in ((0, "tab:blue"), (1, "tab:orange")):
        axes[1].hist(
            gatti_scores[test_indices][y[test_indices] == label],
            bins=40,
            alpha=0.5,
            density=True,
            color=color,
            label=f"test label {label}",
        )
    axes[1].hist(
        unfolded_truth.reshape(-1),
        bins=40,
        weights=unfolded_weights / unfolded_weights.sum(),
        histtype="step",
        color="black",
        label="training OmniFold weights",
    )
    axes[1].set(title="Gatti-filtered pulse scores", xlabel="Score", ylabel="Density")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure3_gatti_em.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    test_y = y[test_indices]
    axes[0].hist(
        logits.detach().numpy()[test_y == 0], bins=35, alpha=0.5, label="test label 0"
    )
    axes[0].hist(
        logits.detach().numpy()[test_y == 1], bins=35, alpha=0.5, label="test label 1"
    )
    axes[0].set(title="Figure 4: Likelihood-ratio scores", xlabel="Logit")
    axes[0].legend()
    axes[1].plot(X[test_indices[0]], label="test input", alpha=0.8)
    axes[1].plot(clones[0].numpy(), label="reverse-diffusion clone", alpha=0.8)
    axes[1].set(title=f"Score-model clone (t_s={transition:.2f})", xlabel="Sample")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure4_bnn_diffusion.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(posterior[:, 0], posterior[:, 1], s=10, alpha=0.6)
    axes[0].set(title="Figure 5: Double-pulse posterior samples",
                xlabel="Energy coordinate", ylabel="Triplet-fraction coordinate")
    axes[1].bar(list(audit), [float(value.mean()) for value in audit.values()])
    axes[1].set(title=f"Fisher audit, Laplace variance={float(variance_estimate.mean()):.3g}",
                ylabel="Mean input Fisher information")
    fig.tight_layout()
    fig.savefig(figures / "figure5_realnvp.png", dpi=150)
    plt.close(fig)

    print(f"Reweighted {len(unfolded_weights)} events and produced three figures in {figures}.")


if __name__ == "__main__":
    main()
