# AI coding assistant instructions

## Collaboration boundaries

- Artyom works exclusively in `src/artyom/` on branch `artyom`.
- Vlad works exclusively in `src/vlad/` on branch `vlad`.
- Shared interfaces are in `src/shared/`; coordinate before changing them.
- Do not push directly to `main`. Work on the assigned branch and use pull requests.
- Never commit datasets or generated `*.npz`, `*.pt`, or `*.pth` files.

## Runtime constraints

Keep PyTorch models small and CPU-compatible. Training demonstrations should
complete in approximately 5–15 seconds on CPU, and should not require a GPU.

## Mathematical definitions

The synthetic waveform is a two-component singlet/triplet decay with a finite
rise time:

`s(t | E, t0, theta) = E * ((1-theta) * r(t-t0; tau_fast, tau_rise) + theta * r(t-t0; tau_slow, tau_rise)) + noise`,

where `r(u; tau, tau_rise) = (exp(-u/tau) - exp(-u/tau_rise))/(tau-tau_rise)`
for `u >= 0` and is zero otherwise. The default decay constants are 4 ns and
45 ns, the rise constant is 2 ns, and additive noise is Gaussian.

The standard PSD Figure of Merit is
`FoM = |mu_n - mu_gamma| / (2.355 * (sigma_n + sigma_gamma))`, with label 0 for
gamma rays and label 1 for neutrons.

The optimal Gatti filter is
`w*_Gatti(t) = (s_n(t) - s_gamma(t)) / sigma^2(t)`.

Optimal Brain Damage uses parameter saliency
`s_i = 0.5 * F_ii * w_i^2`, where `F_ii` is the diagonal Fisher information.
Pruning sparsity must not exceed the specified percolation threshold `p_c = 0.92`.
