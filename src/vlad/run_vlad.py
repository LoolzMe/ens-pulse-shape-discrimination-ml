"""Run Vlad's inference and generative-model demonstrations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from src.shared.data import generate_track_b_pulses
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
    model: LikelihoodRatioMLP, inputs: torch.Tensor, labels: torch.Tensor
) -> LikelihoodRatioMLP:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    classes = torch.unique(labels)
    per_class = max(1, 512 // len(classes))
    selected = torch.cat(
        [
            torch.nonzero(labels == label, as_tuple=False).reshape(-1)[
                torch.randperm(int((labels == label).sum()))[:per_class]
            ]
            for label in classes
        ]
    )
    training_inputs = inputs[selected]
    training_labels = labels[selected]
    for _ in range(2):
        order = torch.randperm(len(training_inputs))
        for indices in order.split(128):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                model(training_inputs[indices]), training_labels[indices]
            )
            loss.backward()
            optimizer.step()
    return model.eval()


def _fit_score_network(
    model: PulseScoreNet, pulses: torch.Tensor, labels: torch.Tensor
) -> PulseScoreNet:
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    classes = torch.unique(labels)
    per_class = max(1, 512 // len(classes))
    selected = torch.cat(
        [
            torch.nonzero(labels == label, as_tuple=False).reshape(-1)[
                torch.randperm(int((labels == label).sum()))[:per_class]
            ]
            for label in classes
        ]
    )
    training_pulses = pulses[selected]
    for _ in range(2):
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
    return model.eval()


def _fit_flow(
    model: RealNVP, context: torch.Tensor, parameters: torch.Tensor
) -> RealNVP:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        order = torch.randperm(len(context))
        for indices in order.split(128):
            optimizer.zero_grad()
            loss = -model.log_prob(parameters[indices], context[indices]).mean()
            loss.backward()
            optimizer.step()
    return model.eval()


def _load_handoff(path: Path):
    if path.is_file():
        with np.load(path) as archive:
            return {key: archive[key] for key in archive.files}
    print(f"{path} not found; generating fallback Track B features.")
    X, y, meta = generate_track_b_pulses()
    theta = meta["theta"]
    return {
        "X": X,
        "y": y,
        "z_qratio": np.sum(X[:, X.shape[1] // 2 :], axis=1)
        / np.sum(X, axis=1),
        "z_pca": np.column_stack((meta["E"], meta["t0"], theta)),
        "lambda_max": float(np.var(X, axis=0).max()),
        "z_vae": np.column_stack((meta["E"], meta["t0"], theta)),
        "z_cnn": X[:, :: max(1, X.shape[1] // 32)][:, :32],
        "z_infonce": X[:, :: max(1, X.shape[1] // 32)][:, :32],
    }


def main() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(1)
    features = _load_handoff(Path("data/exported_features/artyom_outputs.npz"))
    X = np.asarray(features["X"], dtype=np.float32)
    y = np.asarray(features["y"], dtype=np.int64)
    z_qratio = np.asarray(features["z_qratio"]).reshape(-1)
    lambda_max = float(np.asarray(features["lambda_max"]).item())

    means = np.stack((X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)))
    baseline = X[:, : max(1, X.shape[1] // 10)]
    noise_variance = max(float(np.var(baseline)), 1e-6)
    weights = gatti_filter(means[0], means[1], noise_variance)
    gatti_scores = X @ weights
    simulated_reco = gatti_scores + np.random.default_rng(42).normal(0, 0.1, len(y))
    unfolded_truth, unfolded_weights = omnifold_unbinned(
        gatti_scores, simulated_reco, gatti_scores, n_iter=2
    )

    input_features = np.column_stack((z_qratio, np.asarray(features["z_pca"])[:, :2]))
    inputs = torch.from_numpy(input_features.astype(np.float32))
    labels = torch.from_numpy(y.astype(np.float32))
    classifier = LikelihoodRatioMLP(inputs.shape[1])
    classifier = _fit_classifier(classifier, inputs, labels)
    logits = classifier(inputs)
    fisher = diagonal_fisher(classifier, inputs, labels)
    audit = fisher_information_audit(
        classifier,
        {
            "qratio_pca": inputs,
            "vae": torch.from_numpy(np.asarray(features["z_vae"][: len(y), :3],
                                               dtype=np.float32)),
            "cnn": torch.from_numpy(np.asarray(features["z_cnn"][: len(y), :3],
                                               dtype=np.float32)),
        },
    )
    variance_estimate = laplace_predictive_variance(classifier, inputs[:64], fisher)
    obd_prune(classifier, fisher, fraction=0.25)

    all_pulses = torch.from_numpy(X)
    pulse_tensor = all_pulses[:64]
    score_net = _fit_score_network(
        PulseScoreNet(), all_pulses, torch.from_numpy(y)
    )
    clones = reverse_diffusion_clone(score_net, pulse_tensor[:8], n_steps=8)
    transition = speciation_time(max(lambda_max, 1e-12))

    pileup_context = make_double_pulse(torch.from_numpy(X[:64]))
    context = pileup_context
    flow_train_X, _, flow_meta = generate_track_b_pulses(
        n_events=512, d_steps=X.shape[1], seed=43
    )
    train_context = make_double_pulse(torch.from_numpy(flow_train_X))
    train_parameters = torch.from_numpy(
        np.column_stack((flow_meta["E"], flow_meta["theta"])).astype(np.float32)
    )
    flow = _fit_flow(
        RealNVP(context_dim=context.shape[1]), train_context, train_parameters
    )
    with torch.no_grad():
        posterior = flow.sample(context, n_samples=4).numpy()

    figures = Path("figures")
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(weights, color="tab:purple")
    axes[0].set(title="Figure 3: Gatti optimal filter", xlabel="Sample", ylabel="Weight")
    for label, color, name in ((0, "tab:blue", "gamma"), (1, "tab:orange", "neutron")):
        axes[1].hist(gatti_scores[y == label], bins=40, alpha=0.5,
                     density=True, color=color, label=name)
    axes[1].hist(
        unfolded_truth.reshape(-1),
        bins=40,
        weights=unfolded_weights / unfolded_weights.sum(),
        histtype="step",
        color="black",
        label="OmniFold reweighted",
    )
    axes[1].set(title="Gatti-filtered pulse scores", xlabel="Score", ylabel="Density")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "figure3_gatti_em.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(logits.detach().numpy()[y == 0], bins=35, alpha=0.5, label="gamma")
    axes[0].hist(logits.detach().numpy()[y == 1], bins=35, alpha=0.5, label="neutron")
    axes[0].set(title="Figure 4: Likelihood-ratio scores", xlabel="Logit")
    axes[0].legend()
    axes[1].plot(X[0], label="input", alpha=0.8)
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
