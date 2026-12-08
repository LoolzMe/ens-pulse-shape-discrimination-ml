# Pulse Shape Discrimination with Machine Learning

This repository explores detector pulse-shape discrimination (PSD) with classical
features, neural inference, score-based diffusion, normalizing flows, and weight
pruning. The current real-data workflow uses the Majorana Demonstrator subset.

## Project plan

1. **Phase 1 — Shared data contract (`src/shared/`)**
   - Freeze the data-loader contracts and train/validation/test splits for Track A (COMPASS, Majorana) and Track B.
   - Standardize Majorana preprocessing ($Q(t) \to I(t)$ differentiation and baseline subtraction) and verify the `artyom_outputs.npz` handoff schema.

2. **Phase 2 — Parallel core implementation (`artyom` & `vlad` branches)**
   - **Block 1 (Artyom):** Implement classical $Q_{\text{ratio}}$ and linear PCA baselines, train NN 1–3 ($\beta$-VAE, 1D-CNN, InfoNCE), generate Figures 1–2, and export `artyom_outputs.npz`.
   - **Block 2 (Vlad):** Implement the analytical Gatti optimal filter and EM/OmniFold spectrum deconvolution; generate Figure 3.
   - **Block 3 (Vlad):** Train NN 4 (likelihood-ratio MLP, Laplace BNN, OBD weight pruning) and NN 5 (score diffusion + speciation check) using fallback features until handoff; generate Figure 4.

3. **Phase 3 — Integration & generative posterior (`main`)**
   - Plug Artyom's exported `artyom_outputs.npz` into Vlad's Fisher information / Data Processing Inequality audit and regenerate Figure 4.
   - **Block 4 (Vlad):** Train NN 6 (conditional RealNVP) for $p(E, \theta \mid x)$ and double-pulse pile-up tests; generate Figure 5.

4. **Phase 4 — Validation & final report**
   - Run controlled stress tests (timing-jitter and SNR sweeps) and multi-seed error bars across all models.
   - Verify end-to-end CPU reproducibility from a clean `main` branch and assemble the final report around Figures 1–5.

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

COMPASS and synthetic Track B loaders return `(X, y, meta)`, where `X` is a
float32 waveform matrix, `y` is an int64 label vector, and `meta` contains event
parameters and the sample-time grid. COMPASS and synthetic Track B use `0` for
gamma and `1` for neutron.
`load_track_a_compass()` reads the two class CSVs when available and otherwise
uses synthetic Track B data. `generate_track_b_pulses()` provides the synthetic
waveforms directly.
`load_track_a_majorana()` loads Majorana Demonstrator HDF5 waveforms. Its `y`
values come from the selected `target_label` (default: `psd_label_low_avse`) and
do not represent gamma (`0`) and neutron (`1`) classes. With
`target_label="clean_all"`, `y` is `1` only when all four PSD labels are `1`,
and `0` otherwise.
`(X, y, meta, splits) = load_mjd_subset(...)` loads
`data/raw/mjd_complete_subset.npz`. `X` contains 200 float32 samples per event, `y` is an
int64 vector from `target_label` (default: `y_low_avse`), and `meta` includes
`event_id`, energy, timing, detector, pulse-shape, SNR, and sample-time values.
Majorana labels are not gamma/neutron class labels. The loader filters a fixed
master pool by `85 <= t50_idx <= 205`, then selects the first `n_events` rows.
Optional timing jitter is seeded and clipped to 25 samples in either direction.
`splits` contains fixed stratified 70/10/20 train/validation/test row indices.

Call `set_global_seed(42)` before initializing models or running stochastic
training. Fit every unsupervised and supervised method, including PCA, Beta-VAE,
1D-CNN, InfoNCE, Gatti filter, Score MLP, Diffusion, and RealNVP, only on
`splits["train"]`; use `splits["val"]` for model selection and `splits["test"]`
only for final evaluation.

Run Artyom's block with `python -m src.artyom.run_artyom`. It writes Figures 1–2
to `figures/` and the handoff archive to
`data/exported_features/artyom_outputs.npz`. Alongside `z_qratio`, `z_pca`,
`lambda_max`, `z_vae`, `z_cnn`, and `z_infonce`, the archive must contain
`event_id`, `idx_train`, `idx_val`, and `idx_test`. Vlad's script verifies these
identifiers and split indices against its independent loader before using the
handoff. If the archive is absent, it generates fallback features from the same
Majorana subset, fitting PCA and the autoencoder only on training rows.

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
