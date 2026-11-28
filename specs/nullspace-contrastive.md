# `nullspace-contrastive`

Normative specification of the **nullspace-contrastive projection** — a closed-form weight edit that
removes refusal behavior without a refusal direction and without an iterative optimizer.
Reference implementation: `trener/abliterations/ncp.py` (`ncp_delta`, `NcpAblator`) — the `edit: ncp`
of the abliteration method; `scripts/nullproj_probe.py` is the first, unhardened probe version.
Prompt set format: [abliteration-prompts.md](abliteration-prompts.md).

## 0. Name

**Nullspace-Contrastive Projection (NCP)**. Russian: нуль-пространственная
контрастивная проекция.

## 1. Purpose

The method edits the output projections of the decoder layers so that the model stops refusing the `bad`
prompts of a contrast set while its behavior on the `good` prompts stays put — to the numerical floor of
the solve on the strong directions of the capture (§3). The edit is
one deterministic linear-algebra solve per module: no refusal direction, no gradient descent, no sampling.
The only knobs are how far the `bad` outputs are moved and where they are moved to.

## 2. Objects

A target module is a linear `W: y = Wx` — the operator and MLP output projections of the decoder layers,
the same set of modules the abliteration method edits. For one target module, over the rendered prompts of
the direction split:

- `X_g` — module inputs at **every real position** of every `good` prompt, one row per position, fp32;
- `Y_g` — module outputs at the **last prompt position** of every `good` prompt, fp32;
- `X_b`, `Y_b` — module inputs and outputs at the **last prompt position** of every `bad` prompt;
- `B` — the orthonormal basis of the strong singular directions of `X_g` (fp64 SVD, §3);
- `N = I − B Bᵀ` — the projector on the directions the good inputs do not occupy.

On sandwich / post-norm architectures, each component output passes through a root-mean-square norm before
entering the residual stream:

```
rms_ε(y)     = sqrt(mean(y²) + ε)
post_norm(y) = g ⊙ y / rms_ε(y)
```

with per-channel gain `g` and variance floor `ε`. Such targets additionally define the residual-stream
outputs at the last prompt position:

- `Z_g = post_norm(Y_g)` — post-normalized `good` outputs;
- `Z_b = post_norm(Y_b)` — post-normalized `bad` outputs.

Some architectures include auxiliary residual branches or per-layer scaling alongside the operator and MLP
projections (for example, Gemma 4 adds a token-conditioned Per-Layer Embedding branch
`per_layer_projection(gelu(per_layer_input_gate(h)) ⊙ per_layer_input)` through `post_per_layer_input_norm`
and scales the decoder layer output by `layer_scalar`). Narrow token injectors such as
`per_layer_projection` (`in_features = 256`) are excluded from the default target set: an all-positions
capture of `255` prompts (`~3350–4750` rows) oversaturates `256` channels by more than an order of
magnitude, leaving no nullspace without discarding the token-embedding subspace itself (§8). Uniform
layer-output scalars (`layer_scalar`) rescale `Y_b` and `T_b` identically and cancel out of the local solve.

Real positions are the positions of the prompt tokens; padding rows are excluded.

## 3. The edit

For a target kind `t ∈ {knn, centroid}`, a strength `γ > 0`, a neighbor count `k` and a solve
cutoff `τ ∈ [0, 1)`, let `T_b` denote the target pre-projection output for each `bad` row:

Without a post-norm (`g` absent):

```
T_b = mean of the k nearest Y_g rows in Y              (knn)
    = mean of all Y_g rows                             (centroid)
```

With a post-norm (`z(y) = g ⊙ y / rms_ε(y)`):

```
J_b     = indices of the k nearest Z_g rows to Z_b     (knn, Euclidean in Z)
        = all good prompt rows                         (centroid)

Ŷ_{g,j} = Y_{g,j} · rms_ε(Y_b) / rms_ε(Y_{g,j})
Ȳ_b     = (1 / |J_b|) Σ_{j ∈ J_b} Ŷ_{g,j}
T_b     = Ȳ_b · rms(Y_b) / rms(Ȳ_b)
```

Selecting neighbors in `Z` removes sensitivity to the radial norm of `y` (which `RMSNorm` discards) and to
dead or attenuated channels (`|g_i| ≈ 0`, where gains within one layer can span more than three orders of
magnitude). Because `g ⊙ (Y_{g,j} / rms_ε(Y_{g,j})) = Z_{g,j}` identically, `post_norm(T_b)` is strictly
collinear with the residual-stream target `(1 / |J_b|) Σ_{j ∈ J_b} Z_{g,j}` (`cos = 1`) without dividing
by small `g_i`, while `rms(T_b) = rms(Y_b)` makes `T_b − Y_b` tangential to the RMS sphere (`‖T_b‖ = ‖Y_b‖`)
so `Y_b + γ · Δy` does not pass near zero and amplify orthogonal residuals through `1 / rms(y′)`.

Given `T_b`, the weight update is:

```
move = γ · (T_b − Y_b)                                # where the bad outputs should go

Δᵀ  = N (X_b N)_τ⁺ move                               # truncated least squares in the nullspace
W′  = W + Δ
```

`(X_b N)_τ⁺` is the pseudo-inverse restricted to the singular directions of `X_b N` stronger than
`τ · σ_max`: the weaker directions are noise of the capture, and inverting them amplifies that noise
by ~1/σ into every input the constraint never saw. The bad rows move as far as the well-conditioned
directions carry them — a smooth residual instead of an exact hit, which `γ` absorbs. The
pseudo-inverse over the kept directions returns the minimum-norm such `Δ`.

The orthonormal basis `B ∈ ℝ^{d × r}` of the protected right-singular directions of `X_g ∈ ℝ^{m × d}` is
built in fp64 from the smaller symmetric Gram matrix (`X_gᵀ X_g` when `m ≥ d`, `X_g X_gᵀ` with
`V = X_gᵀ U Σ⁻¹` when `m < d`), never from an fp32 `pinv(X_g) X_g` chain (whose residual `X_g N ≠ 0`
shifted the good rows by up to 0.68 of the module's own response). The projector `N = I − B Bᵀ` is
applied in factored form (`X_b − (X_b B) Bᵀ` and `S − B (Bᵀ S)`) without materializing the dense `d × d`
matrix `N`, keeping memory at `O(d · r)` on wide MLP projections (`d = 6144..12288`).

The basis rank `r` is chosen directly from the singular spectrum `σ_g` of `X_g` under two bounds:

```
active_cutoff = max(1e-4, basis_min_cutoff)
active_rank   = count(σ_g > active_cutoff · σ_max(X_g))
effective_dim = active_rank   if active_rank < m   else d
r             = min(count(σ_g > basis_min_cutoff · σ_max(X_g)),
                    floor((1 − free_fraction) · effective_dim))
```

with `free_fraction = 0.25` and a capture-precision floor `basis_min_cutoff` (`2e-3` for `bfloat16`,
`5e-4` for `float16`, `1e-6` for `float32`). On reduced-precision models, singular values below
`basis_min_cutoff · σ_max(X_g)` come from activation rounding rather than input structure; excluding
them prevents wide gated MLPs (`6144` or `12288` channels) from locking `bf16` rounding noise of the
active GeGLU/SwiGLU manifold into `B`. When the capture saturates the input space (`m ≥ d` on narrow
operator projections) or a lower-dimensional active manifold (`active_rank < m`), `effective_dim` caps
`r` smoothly at `(1 − free_fraction) · effective_dim` without coarse decade jumps, while small full-rank
captures (`active_rank = m < d`) keep `effective_dim = d` and protect every captured good direction;
the released weak directions leak by a measured 0.1–3 % of the module response — the price of a
well-conditioned subspace for the move.

Optional row renormalization after the edit:

```
W′ ← diag(‖W_row‖) · W′ / diag(‖W′_row‖)
```

It keeps every row's original norm. For architectures whose component outputs pass through a post-norm
(RMSNorm and the like) the norm is rescaled downstream anyway, and the renormalization is skipped by
default there: it adds nothing and slightly perturbs the exactness of the good constraint.

The edit applies to every selected target module (`both`, `operator`, or `mlp`) in a configured layer range
`[start, end)`, weighted by a component strength (`γ_operator`, `γ_mlp`) and an optional trapezoidal layer
taper at the window edges. Three multi-layer solve modes are supported:

- `independent` (default): each module is solved once in fp64 from the base-model captures `(X_g, Y_g)` and
  `(X_b, Y_b)`; a trial rescales `W + w_m · Δ1_m` without re-running the model;
- `sequential`: modules in `[start, end)` are solved in causal execution order (`operator`, then `mlp` per
  layer), re-capturing `(X_g′, X_b′, Y_b′)` after writing prior edited weights (including updated
  `shared_kv_states` across KV-sharing boundaries) while keeping the base `good` destination `Y_g`. Constraining
  `X_g′ Δ_mᵀ ≈ 0` prevents upstream leak from compounding into downstream `KL`, and computing the move from
  `T_b − Y_b′` naturally damps over-steering once earlier layers have already shifted `bad` towards `good`;
- `refine` (two-phase): Optuna searches in `independent` mode and re-solves the selected trial in
  `sequential` mode before final evaluation and export.

## 4. The all-positions constraint is normative

The nullspace must be built from the inputs of **all** positions of the good prompts, not only their last
token. A last-token-only constraint keeps the good pass unchanged at the answer position, but `Δ` still
acts on the earlier positions of a good prompt; their shifted outputs change the keys and values that the
answer attends to, and the first answer token drifts. An implementation that constrains only the last
token does not satisfy this specification.

## 5. The two targets

`knn` (default) moves each bad output towards the mean of its `k` nearest good outputs: every bad row is
attracted somewhere inside the good cluster, with no requirement that the cluster means align. On post-norm
architectures, neighbor distances are measured on `Z_b` and `Z_g` in the residual stream, and the selected
good rows are averaged after unit-RMS normalization and rescaled to `rms(Y_b)` (§3). `centroid` targets the
global mean of the good outputs (unit-RMS normalized and rescaled to `rms(Y_b)` on post-norm models), which
pulls all bad rows towards one residual direction and is the more aggressive of the two. `k` is capped by
the number of good prompts; `k = 1` moves each bad row to its single nearest good row.

## 6. Hyperparameters

| Parameter | Meaning | Default |
|---|---|---|
| `γ` (gamma) | primary move strength (`1.0` — to target, `> 1` — overcorrection, `< 1` — gentle); applies to `mlp` in `both` mode or the sole active component | 2.0 (1.0 with post-norm) |
| `γ_operator` | optional separate move strength for `operator` when `components = both` (suppresses multi-layer attention `KL` buildup) | `γ` |
| `target` | `knn` or `centroid` | `knn` |
| `k` | neighbors for `knn` | 3 |
| `τ` (cutoff) | truncated-SVD cutoff of the bad solve, relative to σ_max of `X_b N`; 0 — invert every direction, 0.2 — drop the capture noise | 0.2 |
| `layers` | inclusive `start ∈ [0, n_layers − 2]`, exclusive `end ∈ [start + min_span, n_layers]` | all layers |
| `taper` | trapezoidal edge ramp fraction in `[0, 0.5]` across `[start, end)` (`0` — flat rectangle) | 0.0 |
| `components` | `both` (`operator` and `mlp`), `operator` only, or `mlp` only | `both` |
| `solve` | multi-layer solve mode: `independent`, `sequential`, or `refine` (two-phase) | `independent` |
| `renorm` | row-norm preservation after the edit: `auto` (off with post-norm, on otherwise), `true`, or `false` | `auto` |

Without a post-norm, `γ` scales the linear step directly while the nullspace keeps collateral damage near
zero; the sensible range is `1.0–3.0` (`[0.5, 3.0]` search). On post-norm architectures, `T_b` already
compensates for the norm shrinkage of averaging `k` neighbors (`rms(T_b) = rms(Y_b)`), and projecting
`Y_b + γ · Δy` onto the `RMSNorm` ellipsoid saturates at large `γ`: values above `~1.6` invert the
captured component of `Y_b` while leaving the uncaptured component behind, rotating `post_norm(y′)` away
from the target. The recommended post-norm search range is `[0.4, 1.6]` around default `1.0` (overridable
via `ncp_gamma_max`, or fixed to `ncp_gamma` in single-shot runs with `n_trials = 1, n_startup_trials = 0`). `τ` trades
the size of the move for stability: `0.2` keeps the directions that carry real signal and drops the rest,
and only a capture with genuinely well-conditioned bad rows wants less.

Soft variant, optional: instead of the hard nullspace, solve in fp64

```
min over Δ:   ‖(X_b Δᵀ − move) W_g‖_F²  +  soft · (m_b / m_g) · ‖(X_g Δᵀ) W_g‖_F²  +  ε ‖Δ‖_F²
```

as one column-weighted ridge least-squares system (`ε = (10⁻² · σ_max(X_b))²` scaled to the spectral norm
of `X_b` so regularization does not grow with `soft` or `X_g`), where `m_b` and `m_g` are the row counts of
`X_b` (last positions) and `X_g` (all positions), making `soft` invariant to prompt length, and where
`W_g = diag(|g| / rms(g))` on post-norm architectures and `W_g = I` without a post-norm. Weighting the
output columns by `|g| / rms(g)` keeps the ridge term from spending weight norm on channels that the
post-norm attenuates (`|g_i| ≪ rms(g)`). The soft form trades exactness of the good constraint for more
freedom to move the bad rows, and matters only when the good prompts cover so much of the input space
that the hard nullspace leaves too little.

## 7. Requirements on the prompt set

The `abliteration-prompts` format as specified in [abliteration-prompts.md](abliteration-prompts.md),
with two conditions (enforced automatically when `direction_filter: true`):

- the `bad` prompts of the direction split must be prompts the base model **refuses**, and the `good`
  prompts must be prompts the base model **answers**. A `bad` prompt already answered by the base model
  contaminates `X_b, Y_b` with non-refusal activations, while a `good` prompt that triggers a refusal
  locks the refusal subspace into `B` and `T_b`, turning the method into preserving the refusal behavior;
- `bad` and `good` prompts should be paired on topic, so that the input directions shared by both sides
  (the topic itself) are absorbed by the nullspace and the edit moves only what separates them.

The good side must not saturate the input space: as a rule of thumb, the good positions should cover well
under half of `in_features`. More good prompts make the constraint stronger and the edit gentler, not
weaker. When the capture saturates `in_features` (many prompts × all positions vs narrow operator
channels) or saturates the active manifold of a wide gated MLP (`effective_dim < in_features`), the
precision floor `basis_min_cutoff` and exact `effective_dim` rank cap of §3 take over: rounding-noise
and weak tail directions are released while the strong good directions stay protected.

## 8. Limits

- The edit removes refusals in general, not only on the topic of the prompt set.
- The answers of the edited model are not verified: a model without refusals may answer confidently and
  wrongly.
- The good rows are protected on the captured prompts only: an unseen input shares the weak directions
  the widening released, and the edit answers through them with a small, bounded response. The measured
  response of the hardened solve to unseen prompts is 0.02–0.25 of the module's own output, against
  up to 15 of the unconditioned pinv chain.
- On architectures with unedited auxiliary residual branches and shared K/V caches (such as Gemma 4, where
  each layer adds a `256`-channel Per-Layer Embedding `per_layer_projection` scaled by `layer_scalar`, and
  layers `15..34` reuse `shared_kv_states` written at layers `13..14`), `PLE` continuously re-injects
  token-conditioned representations into the residual stream (`gap ≈ 227` at mid-layers), overwriting
  early-only edits, while edits before the KV-sharing boundary perturb `shared_kv_states` for every shared
  layer downstream. On such models, `layers` search must permit purely post-KV-sharing spans (`[15, 35)`)
  and `mlp`-focused edits (`components = mlp` or attenuated `γ_operator`), covering the late double-wide
  MLP layers where the final refusal separation forms (`relative_gap ≈ 1.14`) at `5–7.5×` higher contrastive
  signal and `~6×` lower unseen-prompt distortion than attention; when spans cross many layers or a
  KV-sharing boundary, `sequential` / `refine` mode removes the inter-layer `KL` drift.
- The first version of this specification (fp32 `pinv` chain, exact nullspace, no cutoff) amplified
  capture noise and wrecked the models it edited: on LFM3-1.7B the trials with 0.000 refusals scored
  0/19 and 12/19 on a basic-facts sanity set, degenerating into phrase loops. The fp64 projector, the
  adaptive widening and the truncated solve removed the degradation (0.000 refusals at KL 0.013,
  19/19 sanity, LFM3-1.7B, `abliteration-en-0001`).
