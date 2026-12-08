# Pulse Shape Discrimination with Machine Learning

This repository explores detector pulse-shape discrimination (PSD) with classical
features, neural inference, score-based diffusion, normalizing flows, and weight
pruning.

## Repository layout and collaboration

Artyom works only in `src/artyom/` on the `artyom` branch. Vlad works only in
`src/vlad/` on the `vlad` branch. Shared interfaces live in `src/shared/`;
coordinate changes there before committing. Do not edit the other collaborator's
directory.

Typical branch workflow:

1. Start from an up-to-date `main` and create or switch to your assigned branch:
   `git switch artyom` or `git switch vlad`.
2. Make changes only in your assigned directory, except for coordinated shared
   interface or documentation changes.
3. Run the project scripts and checks, then commit your changes on your branch.
4. Push your branch and open a pull request targeting `main`.
5. Address review feedback on the same branch and merge through the pull request.

Do not commit data files or generated model artifacts. The raw and exported data
directories preserve their layout with `.gitkeep` files.

## Data interface and handoff

Both tracks use the shared interface `(X, y, meta)`: `X` is a float32 matrix of
waveforms with shape `(events, samples)`, `y` is an int64 vector (`0` for gamma,
`1` for neutron), and `meta` contains event parameters and the sample-time grid.
`load_track_a_compass()` reads the two class CSVs when available and otherwise
uses synthetic Track B data. `generate_track_b_pulses()` provides the synthetic
waveforms directly.

Run Artyom's block with `python -m src.artyom.run_artyom`. It writes Figures 1–2
to `figures/` and the handoff archive to
`data/exported_features/artyom_outputs.npz`. The archive contains `X`, `y`,
`z_qratio`, `z_pca`, `lambda_max`, `z_vae`, `z_cnn`, and `z_infonce`. Vlad's
script reads this contract, or generates fallback features when the archive is
absent, and writes Figures 3–5.

## Analysis blocks

| Block | Owner | Methods | Outputs |
| --- | --- | --- | --- |
| 1 | Artyom | Classical baselines, NN 1–3 (Beta-VAE, pulse CNN, InfoNCE) | Figures 1–2 and `artyom_outputs.npz` |
| 2 | Vlad | Gatti optimal filter and EM/OmniFold spectrum deconvolution | Figure 3 |
| 3 | Vlad | NN 4–5: likelihood-ratio MLP, Fisher/Laplace audit, OBD pruning, score diffusion | Figure 4 |
| 4 | Vlad | NN 6: conditional RealNVP posterior flow | Figure 5 |

## Setup

Install the dependencies with `pip install -r requirements.txt`. The scripts are
intended for lightweight CPU execution; no GPU is required.
