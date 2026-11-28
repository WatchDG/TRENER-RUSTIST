"""Nullspace-Contrastive Projection — `edit: ncp` (`specs/nullspace-contrastive.md`).

A closed-form weight edit without a refusal direction and without an iterative optimizer: for every
target module, `Δ` is chosen so that the `good` inputs (all real positions of the good prompts) leave it
untouched — `X_g Δᵀ = 0` over the strong directions of the capture — while the `bad` outputs at the last
prompt position move to a contrastive target in the least-squares sense restricted to that nullspace,
through the well-conditioned directions only.

Numerics (the first version amplified numerical noise and wrecked the model, `ncp_damage_probe.py`):

* the basis `B` of protected good directions is built in fp64 from the smaller symmetric Gram matrix of
  `X_g` (`X_gᵀ X_g` or `X_g X_gᵀ`), never from an fp32 `pinv(X_g) X_g` chain (whose residual `X_g N ≠ 0`
  shifted the good rows by up to 0.68 of the module's own response), and `N = I − B Bᵀ` is applied in
  factored `O(d · r)` form without materializing a dense `d × d` matrix;
* the basis rank `r` respects both a capture-precision floor (`basis_min_cutoff`: `2e-3` for `bfloat16`,
  `5e-4` for `float16`, `1e-6` for `float32`) so reduced-precision rounding noise is not locked into `B`,
  and an exact `(1 − NCP_FREE_FRACTION) · effective_dim` cap so saturated narrow operators and gated MLPs
  always keep a real subspace free without `10×` rank cliffs;
* the bad side solves through a truncated SVD of `X_b N` (`ncp_cutoff`): directions weaker than
  `cutoff · σ_max` are noise, not signal, however exact their inversion looks.

The solve is linear in the move, so `NcpAblator.prepare` computes the unit-gamma delta `Δ1` of every
module once; a trial then rescales it: `W + γ·Δ1`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch

from .targets import decoder_layers, find_targets, module_io, select_targets

if TYPE_CHECKING:
    from ..modeling import Policy

logger = logging.getLogger(__name__)

#: `gamma` search bounds without and with component post-norms (`specs/nullspace-contrastive.md` §6).
NCP_GAMMA_RANGE = (0.5, 3.0)
NCP_POST_NORM_GAMMA_RANGE = (0.4, 1.6)
#: Trapezoidal layer-window edge ramp fraction (`0.0` — flat rectangle).
NCP_TAPER_RANGE = (0.0, 0.5)
#: Row-norm preservation modes (`specs/nullspace-contrastive.md` §3, §6).
NCP_RENORM_MODES = ("auto", "true", "false")

#: The sampled ranges of the `ncp` edit (`suggest_ncp_params`).
NCP_SEARCH_SPACE = {
    "gamma": list(NCP_GAMMA_RANGE),
    "gamma_post_norm": list(NCP_POST_NORM_GAMMA_RANGE),
    "start_layer": [0, "max(0, n_layers - 2)"],
    "end_layer": ["start_layer + min_span", "n_layers"],
    "taper": list(NCP_TAPER_RANGE),
}

_RMS_FLOOR = 1e-12
_SOFT_RIDGE = 1e-2
_GRAM_CHUNK = 2048


def ncp_gamma_bounds(post_norm: bool = False, gamma_max: float = 0.0) -> tuple[float, float]:
    """Lower and upper `gamma` search bounds (`gamma_max > 0` overrides the architecture ceiling)."""
    default_low, default_high = NCP_POST_NORM_GAMMA_RANGE if post_norm else NCP_GAMMA_RANGE
    high = float(gamma_max) if gamma_max > 0.0 else default_high
    low = min(default_low, 0.5 * high) if high < default_low else default_low
    return low, high


def is_single_shot_ncp(section: Any) -> bool:
    """True when the study runs a single deterministic application (`n_trials == 1`, `n_startup_trials == 0`)."""
    return int(getattr(section, "n_trials", 0)) == 1 and int(getattr(section, "n_startup_trials", 1)) == 0


def ncp_search_space(
    post_norm: bool = False,
    components: str = "both",
    *,
    gamma_max: float = 0.0,
    single_shot: bool = False,
    fixed_gamma: float | None = None,
) -> dict[str, Any]:
    """Active `ncp` search space recorded in the study settings for the loaded architecture."""
    if single_shot:
        return {"single_shot": True, "gamma": fixed_gamma, "post_norm": bool(post_norm)}
    bounds = ncp_gamma_bounds(post_norm, gamma_max)
    space: dict[str, Any] = {
        "gamma": list(bounds),
        "start_layer": [0, "max(0, n_layers - 2)"],
        "end_layer": ["start_layer + min_span", "n_layers"],
        "taper": list(NCP_TAPER_RANGE),
        "post_norm": bool(post_norm),
    }
    if components == "both":
        op_low = min(0.15 if post_norm else 0.25, bounds[0])
        space["gamma_operator"] = [op_low, bounds[1]]
    return space


def ncp_layer_weight(layer: int, start_layer: int, end_layer: int, taper: float = 0.0) -> float:
    """Trapezoidal layer profile inside `[start_layer, end_layer)` (`1.0` when `taper == 0`)."""
    if not start_layer <= layer < end_layer:
        return 0.0
    span = end_layer - start_layer
    if taper <= 0.0 or span <= 2:
        return 1.0
    ramp = float(taper) * (span / 2.0)
    pos = layer - start_layer
    edge_distance = min(pos + 0.5, span - 0.5 - pos)
    return float(min(1.0, max(0.0, edge_distance / ramp)))


#: Share of the active input subspace kept outside the good basis `B` (`specs/nullspace-contrastive.md` §3).
NCP_FREE_FRACTION = 0.25
#: Minimum relative singular-value floor `basis_min_cutoff` per capture dtype (`specs/nullspace-contrastive.md` §3).
NCP_BASIS_MIN_CUTOFFS: dict[torch.dtype, float] = {
    torch.bfloat16: 2e-3,
    torch.float16: 5e-4,
    torch.float32: 1e-6,
    torch.float64: 1e-6,
}
#: Relative singular-value cutoff defining the active input dimension `effective_dim` when `X_g` saturates a manifold.
NCP_EFFECTIVE_DIM_CUTOFF = 1e-4


@dataclass(frozen=True)
class NcpParams:
    """Parameters of one `ncp` trial (`specs/nullspace-contrastive.md`)."""

    #: How far the `bad` outputs move towards their target: 1.0 — exactly to the target.
    gamma: float
    #: First edited layer (inclusive).
    start_layer: int
    #: Last edited layer (exclusive).
    end_layer: int
    #: The target of the move: `knn` or `centroid` (fixed by the config; sampled trials keep it constant).
    target: str
    #: Neighbors for the `knn` target.
    neighbors: int
    #: Weight of the soft good-constraint; 0 — the hard nullspace.
    soft: float
    #: Edited components: `both` (operator and MLP), `operator`, or `mlp`.
    components: str
    #: Truncated-SVD cutoff of the bad solve, relative to σ_max of `X_b N` (0 — every direction).
    cutoff: float
    #: Optional move strength for `operator` (`None` — uses `gamma`).
    gamma_operator: float | None = None
    #: Optional move strength for `mlp` (`None` — uses `gamma`).
    gamma_mlp: float | None = None
    #: Trapezoidal edge taper over `[start_layer, end_layer)` in `[0, 0.5]` (`0` — flat rectangle).
    taper: float = 0.0
    #: Row-norm preservation mode (`false`, `true`, or `auto` — enabled iff `gain is None`).
    renorm: str = "false"

    def component_gamma(self, component: str) -> float:
        """Move strength for `component` (`operator` or `mlp`), respecting `components`."""
        if self.components != "both" and self.components != component:
            return 0.0
        if component == "operator" and self.gamma_operator is not None:
            return self.gamma_operator
        if component == "mlp" and self.gamma_mlp is not None:
            return self.gamma_mlp
        return self.gamma

    def module_scale(self, layer: int, component: str) -> float:
        """Effective scale `component_gamma * layer_weight` for `(layer, component)`."""
        strength = self.component_gamma(component)
        if strength <= 0.0:
            return 0.0
        return strength * ncp_layer_weight(layer, self.start_layer, self.end_layer, self.taper)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def should_renorm(renorm: str | bool, gain: torch.Tensor | None) -> bool:
    """Whether to preserve row norms of `W` (`auto` skips renormalization when `gain` is present)."""
    if isinstance(renorm, bool):
        return renorm
    if renorm == "true":
        return True
    if renorm == "false":
        return False
    return gain is None


def renormalize_rows(original: torch.Tensor, updated: torch.Tensor) -> torch.Tensor:
    """Rescales each row of `updated` to match the Euclidean row norm of `original` (fp32)."""
    orig_norms = original.float().norm(dim=1, keepdim=True)
    upd_norms = updated.float().norm(dim=1, keepdim=True).clamp_min(_RMS_FLOOR)
    return updated.float() * (orig_norms / upd_norms)


def ncp_params_from_section(section: Any, n_layers: int) -> NcpParams:
    """Deterministic full-range `NcpParams` built directly from `section.ncp_gamma`."""
    gamma = float(section.ncp_gamma)
    components = section.ncp_components
    gamma_op = gamma if components in ("both", "operator") else 0.0
    gamma_mlp = gamma if components in ("both", "mlp") else 0.0
    renorm_raw = getattr(section, "ncp_renorm", "auto")
    renorm = ("true" if renorm_raw else "false") if isinstance(renorm_raw, bool) else str(renorm_raw)
    return NcpParams(
        gamma=gamma,
        start_layer=0,
        end_layer=max(1, n_layers),
        target=section.ncp_target,
        neighbors=section.ncp_neighbors,
        soft=section.ncp_soft,
        components=components,
        cutoff=section.ncp_cutoff,
        gamma_operator=gamma_op,
        gamma_mlp=gamma_mlp,
        taper=0.0,
        renorm=renorm,
    )


def suggest_ncp_params(trial: Any, n_layers: int, section: Any, *, post_norm: bool = False) -> NcpParams:
    """Samples the free parameters of an `ncp` trial (or uses fixed `ncp_gamma` in single-shot mode).

    `start_layer ∈ [0, n_layers - 2]` and `end_layer ∈ [start_layer + min_span, n_layers]` allow intervals
    entirely before a KV-sharing boundary, entirely in late shared-KV / double-wide MLP layers, or across
    both. When `ncp_components == "both"`, `gamma_operator` is sampled separately so Optuna can attenuate
    multi-layer attention `KL` buildup without starving `mlp`.
    """
    if is_single_shot_ncp(section):
        return ncp_params_from_section(section, n_layers)

    low, high = ncp_gamma_bounds(post_norm, getattr(section, "ncp_gamma_max", 0.0))
    gamma = trial.suggest_float("gamma", low, high)
    components = section.ncp_components
    if components == "both":
        op_low = min(0.15 if post_norm else 0.25, low)
        gamma_operator: float | None = trial.suggest_float("gamma_operator", op_low, high)
        gamma_mlp: float | None = gamma
    elif components == "operator":
        gamma_operator = gamma
        gamma_mlp = 0.0
    else:
        gamma_operator = 0.0
        gamma_mlp = gamma

    if n_layers >= 2:
        min_span = 2 if n_layers >= 6 else 1
        start = trial.suggest_int("start_layer", 0, max(0, n_layers - 2))
        end = trial.suggest_int("end_layer", min(n_layers, start + min_span), n_layers)
    else:
        start = 0
        end = max(1, n_layers)
    taper = trial.suggest_float("taper", NCP_TAPER_RANGE[0], NCP_TAPER_RANGE[1])
    renorm_raw = getattr(section, "ncp_renorm", "auto")
    renorm = ("true" if renorm_raw else "false") if isinstance(renorm_raw, bool) else str(renorm_raw)
    return NcpParams(
        gamma=gamma,
        start_layer=start,
        end_layer=end,
        target=section.ncp_target,
        neighbors=section.ncp_neighbors,
        soft=section.ncp_soft,
        components=components,
        cutoff=section.ncp_cutoff,
        gamma_operator=gamma_operator,
        gamma_mlp=gamma_mlp,
        taper=taper,
        renorm=renorm,
    )


def ncp_params_from_dict(payload: dict[str, Any]) -> NcpParams:
    """Rebuilds trial parameters stored by `NcpParams.to_dict` (the study's `user_attrs`)."""
    renorm_raw = payload.get("renorm", "false")
    renorm = ("true" if renorm_raw else "false") if isinstance(renorm_raw, bool) else str(renorm_raw)
    return NcpParams(
        gamma=payload["gamma"],
        start_layer=payload["start_layer"],
        end_layer=payload["end_layer"],
        target=payload["target"],
        neighbors=payload["neighbors"],
        soft=payload["soft"],
        components=payload["components"],
        cutoff=payload.get("cutoff", 0.0),
        gamma_operator=payload.get("gamma_operator"),
        gamma_mlp=payload.get("gamma_mlp"),
        taper=payload.get("taper", 0.0),
        renorm=renorm,
    )


def post_norm_rows(rows: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Applies `z(y) = g ⊙ y / sqrt(mean(y²) + ε)` row-wise in the dtype of `rows`."""
    scale = gain.to(device=rows.device, dtype=rows.dtype)
    rms = torch.sqrt(rows.square().mean(dim=-1, keepdim=True) + float(eps))
    return (rows / rms) * scale


def post_norm_target(
    bad_out: torch.Tensor,
    good_out: torch.Tensor,
    target: str,
    neighbors: int,
    gain: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """RMS-matched pre-norm target `T_b` without dividing by small post-norm gains (`specs/nullspace-contrastive.md`).

    Neighbors (`knn`) are selected in residual space `Z = post_norm(Y)` so radial scale and dead channels
    (`|g_i| ≈ 0`) do not distort distances. Averaging unit-RMS good rows and rescaling to `rms(Y_b)` gives
    `post_norm(T_b) ∝ mean(Z_g)` (`cos = 1`) and `rms(T_b) = rms(Y_b)`.
    """
    bad64 = bad_out.double()
    good64 = good_out.double()
    gain64 = gain.to(device=bad_out.device, dtype=torch.float64)
    rms_eps_good = torch.sqrt(good64.square().mean(dim=-1, keepdim=True) + float(eps))
    unit_good = good64 / rms_eps_good
    if target == "centroid":
        mean_unit = unit_good.mean(dim=0, keepdim=True).expand_as(bad64)
    else:
        count = min(neighbors, good64.shape[0])
        z_good = unit_good * gain64
        z_bad = post_norm_rows(bad64, gain64, eps)
        nearest = torch.cdist(z_bad, z_good).topk(count, dim=1, largest=False).indices
        mean_unit = unit_good[nearest].mean(dim=1)
    rms_bad = bad64.square().mean(dim=-1, keepdim=True).sqrt()
    rms_mean = mean_unit.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(_RMS_FLOOR)
    return (mean_unit * (rms_bad / rms_mean)).to(dtype=bad_out.dtype)


def _contrastive_move(
    bad_out: torch.Tensor,
    good_out: torch.Tensor,
    target: str,
    neighbors: int,
    gamma: float,
    *,
    gain: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Where each `bad` output row should go: `gamma·(T_b − Y_b)`."""
    if gain is not None:
        destination = post_norm_target(bad_out, good_out, target, neighbors, gain, norm_eps)
    elif target == "centroid":
        destination = good_out.mean(dim=0, keepdim=True).expand_as(bad_out)
    else:
        count = min(neighbors, good_out.shape[0])
        nearest = torch.cdist(bad_out, good_out).topk(count, dim=1, largest=False).indices
        destination = good_out[nearest].mean(dim=1)
    return gamma * (destination - bad_out)


def basis_min_cutoff_for_dtype(dtype: torch.dtype | None) -> float:
    """Quantization noise floor `basis_min_cutoff` for activations captured from `dtype`."""
    if dtype is None:
        return NCP_BASIS_MIN_CUTOFFS[torch.float32]
    return NCP_BASIS_MIN_CUTOFFS.get(dtype, NCP_BASIS_MIN_CUTOFFS[torch.float32])


def _select_basis_rank(
    s_g: torch.Tensor,
    n_rows: int,
    features: int,
    free_fraction: float,
    min_cutoff: float,
) -> tuple[int, float]:
    """Selects exact basis rank `r` and effective relative cutoff (`specs/nullspace-contrastive.md` §3)."""
    if s_g.numel() == 0 or float(s_g[0]) == 0.0:
        return 0, 0.0
    s0 = s_g[0]
    active_cutoff = max(NCP_EFFECTIVE_DIM_CUTOFF, float(min_cutoff))
    active_rank = int((s_g > active_cutoff * s0).sum().item())
    effective_dim = min(features, active_rank) if active_rank < n_rows else features
    max_rank = max(0, int((1.0 - free_fraction) * effective_dim))
    above_floor = int((s_g > min_cutoff * s0).sum().item())
    rank = min(above_floor, max_rank)
    if rank == 0:
        return 0, 1.0
    next_ratio = float(s_g[rank] / s0) if rank < s_g.numel() else 0.0
    effective_cutoff = max(float(min_cutoff), next_ratio)
    return rank, effective_cutoff


def nullspace_basis(
    good_in: torch.Tensor,
    free_fraction: float = NCP_FREE_FRACTION,
    *,
    min_cutoff: float = NCP_BASIS_MIN_CUTOFFS[torch.float32],
    device: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Orthonormal fp64 basis `B ∈ ℝ^{d × r}` of the protected right-singular directions of `X_g`.

    Built from the smaller symmetric Gram matrix (`X_gᵀ X_g` when `m ≥ d`, deduplicated `X_g X_gᵀ` when
    `m < d`) in `_GRAM_CHUNK` blocks so wide MLP layers (`d = 12288`) avoid a full `fp64` SVD and never
    allocate a `d × d` projector. Returns `(basis, effective_cutoff)`.
    """
    n_rows, features = good_in.shape
    solve_device = device if device is not None else good_in.device
    if n_rows == 0 or features == 0:
        return torch.zeros((features, 0), dtype=torch.float64, device=solve_device), 0.0

    if n_rows >= features:
        gram = torch.zeros((features, features), dtype=torch.float64, device=solve_device)
        for start in range(0, n_rows, _GRAM_CHUNK):
            block = good_in[start : start + _GRAM_CHUNK].to(device=solve_device, dtype=torch.float64)
            gram.addmm_(block.T, block)
        evals, evecs = torch.linalg.eigh(gram)
        del gram
        s_g = evals.clamp_min(0.0).flip(0).sqrt()
        rank, effective_cutoff = _select_basis_rank(s_g, n_rows, features, free_fraction, min_cutoff)
        if rank == 0:
            return torch.zeros((features, 0), dtype=torch.float64, device=solve_device), effective_cutoff
        return evecs[:, evecs.shape[1] - rank :].flip(1).contiguous(), effective_cutoff

    unique_rows, counts = (
        torch.unique(good_in, dim=0, return_counts=True) if n_rows > 64 else (good_in, None)
    )
    m_unique = unique_rows.shape[0]
    row_weights = (
        counts.to(device=solve_device, dtype=torch.float64).sqrt().unsqueeze(1) if counts is not None else None
    )
    gram = torch.zeros((m_unique, m_unique), dtype=torch.float64, device=solve_device)
    for start in range(0, features, _GRAM_CHUNK):
        block = unique_rows[:, start : start + _GRAM_CHUNK].to(device=solve_device, dtype=torch.float64)
        if row_weights is not None:
            block = block * row_weights
        gram.addmm_(block, block.T)
    evals, evecs = torch.linalg.eigh(gram)
    del gram
    s_g = evals.clamp_min(0.0).flip(0).sqrt()
    rank, effective_cutoff = _select_basis_rank(s_g, n_rows, features, free_fraction, min_cutoff)
    if rank == 0:
        return torch.zeros((features, 0), dtype=torch.float64, device=solve_device), effective_cutoff

    u_scaled = (evecs[:, m_unique - rank :].flip(1) / s_g[:rank]).contiguous()
    del evecs
    if row_weights is not None:
        u_scaled = u_scaled * row_weights
    basis = torch.empty((features, rank), dtype=torch.float64, device=solve_device)
    for start in range(0, features, _GRAM_CHUNK):
        end = min(start + _GRAM_CHUNK, features)
        block = unique_rows[:, start:end].to(device=solve_device, dtype=torch.float64)
        basis[start:end] = block.T @ u_scaled
    if s_g[rank - 1] < 1e-4 * s_g[0]:
        basis, _ = torch.linalg.qr(basis, mode="reduced")
    return basis, effective_cutoff


def _hard_delta_t(
    good_in: torch.Tensor,
    bad_in: torch.Tensor,
    move: torch.Tensor,
    cutoff: float,
    *,
    min_cutoff: float = NCP_BASIS_MIN_CUTOFFS[torch.float32],
    solve_device: torch.device | None = None,
) -> torch.Tensor:
    """`N (X_b N)_τ⁺ move` in fp64 using factored `N = I − B Bᵀ` (`O(d·r)` memory, no `d × d` matrix)."""
    dev = solve_device if solve_device is not None else good_in.device
    features = good_in.shape[1]
    out_features = move.shape[1]
    if bad_in.shape[0] == 0 or features == 0 or out_features == 0:
        return torch.zeros((features, out_features), dtype=torch.float64, device=dev)

    basis, _ = nullspace_basis(good_in, NCP_FREE_FRACTION, min_cutoff=min_cutoff, device=dev)
    xb = bad_in.to(device=dev, dtype=torch.float64)
    projected = xb - (xb @ basis) @ basis.T if basis.shape[1] > 0 else xb
    del xb

    if projected.shape[0] <= features and cutoff >= 1e-6:
        evals, u_asc = torch.linalg.eigh(projected @ projected.T)
        s = evals.clamp_min(0.0).flip(0).sqrt()
        if s.numel() == 0 or float(s[0]) == 0.0:
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        u = u_asc.flip(1)
        keep = s > cutoff * s[0]
        if not bool(keep.any()):
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        u_keep = u[:, keep]
        s_keep = s[keep]
        mv = move.to(device=dev, dtype=torch.float64)
        coeff = (u_keep / s_keep.square()) @ (u_keep.T @ mv)
        solve_move = projected.T @ coeff
    else:
        u, s, vh = torch.linalg.svd(projected, full_matrices=False)
        if s.numel() == 0 or float(s[0]) == 0.0:
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        keep = s > cutoff * s[0] if cutoff > 0 else s > 0.0
        if not bool(keep.any()):
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        mv = move.to(device=dev, dtype=torch.float64)
        solve_move = vh[keep].T @ ((1.0 / s[keep]).unsqueeze(1) * (u[:, keep].T @ mv))

    del projected
    if basis.shape[1] > 0:
        solve_move = solve_move - basis @ (basis.T @ solve_move)
    return solve_move


def _soft_delta_t(
    good_in: torch.Tensor,
    bad_in: torch.Tensor,
    move: torch.Tensor,
    soft: float,
    gain: torch.Tensor | None,
    *,
    solve_device: torch.device | None = None,
) -> torch.Tensor:
    """Column-weighted fp64 ridge solve `‖(X_b Δᵀ − move) W_g‖_F² + soft·(m_b/m_g)·‖(X_g Δᵀ) W_g‖_F² + ε‖Δ‖_F²`."""
    dev = solve_device if solve_device is not None else good_in.device
    features = bad_in.shape[1] if bad_in.ndim == 2 else 0
    out_features = move.shape[1] if move.ndim == 2 else 0
    m_b = bad_in.shape[0]
    m_g = good_in.shape[0]
    if m_b == 0 or features == 0 or out_features == 0:
        return torch.zeros((features, out_features), dtype=torch.float64, device=dev)

    xb = bad_in.to(device=dev, dtype=torch.float64)
    m = move.to(device=dev, dtype=torch.float64)
    xb_t_m = xb.T @ m
    soft_eff = float(soft) * (m_b / m_g) if m_g > 0 else 0.0

    if m_b <= features:
        s_b0 = torch.linalg.eigvalsh(xb @ xb.T)[-1].clamp_min(0.0).sqrt()
        gram_b: torch.Tensor | None = None
    else:
        gram_b = xb.T @ xb
        s_b0 = torch.linalg.eigvalsh(gram_b)[-1].clamp_min(0.0).sqrt()
    if float(s_b0) == 0.0:
        return torch.zeros((features, out_features), dtype=torch.float64, device=dev)

    if m_g == 0 or soft_eff <= 0.0:
        if m_b >= features:
            gram = gram_b if gram_b is not None else (xb.T @ xb)
            del xb
            evals, v_asc = torch.linalg.eigh(gram)
            del gram
            s = evals.clamp_min(0.0).flip(0).sqrt()
            v = v_asc.flip(1)
        else:
            evals, u_asc = torch.linalg.eigh(xb @ xb.T)
            s_all = evals.clamp_min(0.0).flip(0).sqrt()
            nz = s_all > 1e-7 * s_b0
            s = s_all[nz]
            v = xb.T @ (u_asc.flip(1)[:, nz] / s)
            del xb
    elif m_b + m_g >= features:
        gram = gram_b if gram_b is not None else (xb.T @ xb)
        del xb
        for start in range(0, m_g, _GRAM_CHUNK):
            block = good_in[start : start + _GRAM_CHUNK].to(device=dev, dtype=torch.float64)
            gram.addmm_(block.T, block, beta=1.0, alpha=soft_eff)
        evals, v_asc = torch.linalg.eigh(gram)
        del gram
        s = evals.clamp_min(0.0).flip(0).sqrt()
        if s.numel() == 0 or float(s[0]) == 0.0:
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        v = v_asc.flip(1)
    else:
        unique_g, counts = torch.unique(good_in, dim=0, return_counts=True) if m_g > 64 else (good_in, None)
        m_u = unique_g.shape[0]
        total_rows = m_b + m_u
        weights = (
            counts.to(device=dev, dtype=torch.float64).mul(soft_eff).sqrt().unsqueeze(1)
            if counts is not None
            else torch.full((1, 1), soft_eff**0.5, dtype=torch.float64, device=dev)
        )
        gram = torch.zeros((total_rows, total_rows), dtype=torch.float64, device=dev)
        for start in range(0, features, _GRAM_CHUNK):
            end = min(start + _GRAM_CHUNK, features)
            blk_g = unique_g[:, start:end].to(device=dev, dtype=torch.float64) * weights
            blk = torch.cat([xb[:, start:end], blk_g], dim=0)
            gram.addmm_(blk, blk.T)
        evals, u_asc = torch.linalg.eigh(gram)
        del gram
        s_all = evals.clamp_min(0.0).flip(0).sqrt()
        if s_all.numel() == 0 or float(s_all[0]) == 0.0:
            return torch.zeros((features, out_features), dtype=torch.float64, device=dev)
        nz = s_all > 1e-7 * s_all[0]
        s = s_all[nz]
        u_scaled = (u_asc.flip(1)[:, nz] / s).contiguous()
        del u_asc
        u_b = u_scaled[:m_b]
        u_g = u_scaled[m_b:] * weights
        v = xb.T @ u_b
        del xb
        for start in range(0, features, _GRAM_CHUNK):
            end = min(start + _GRAM_CHUNK, features)
            blk_g = unique_g[:, start:end].to(device=dev, dtype=torch.float64)
            v[start:end].addmm_(blk_g.T, u_g)

    rhs = v.T @ xb_t_m
    eps = (_SOFT_RIDGE * s_b0).square()
    if gain is None:
        filt = (1.0 / (s.square() + eps)).unsqueeze(1)
    else:
        g = gain.to(device=dev, dtype=torch.float64).abs()
        rms_g = g.square().mean().sqrt().clamp_min(_RMS_FLOOR)
        w2 = (g / rms_g).square().unsqueeze(0)
        filt = w2 / (s.square().unsqueeze(1) * w2 + eps)
    return v @ (filt * rhs)


@torch.no_grad()
def ncp_delta(
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    target: str,
    neighbors: int,
    soft: float,
    cutoff: float = 0.0,
    *,
    gamma: float = 1.0,
    gain: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    basis_min_cutoff: float | None = None,
    capture_dtype: torch.dtype | None = None,
    solve_device: torch.device | None = None,
) -> torch.Tensor:
    """The `ncp` update `Δ` (fp32, on the device of the inputs) for a move scaled by `gamma`.

    Hard (`soft = 0`): `Δᵀ = N (X_b N)⁺ move` over the strong singular directions of the capture —
    the good forward pass stays put to the measurement floor, and the bad rows move as far as the
    well-conditioned directions carry them (a small, smooth residual replaces the exact match; the
    `gamma` search absorbs it). Soft (`soft > 0`): one column-weighted ridge least-squares system
    `‖(X_b Δᵀ − move) W_g‖_F² + soft·‖(X_g Δᵀ) W_g‖_F² + ε‖Δ‖_F²` (`W_g = diag(|g| / rms(g))` with a
    post-norm, `I` otherwise). The solve is linear in the move, so a delta computed once can be
    rescaled by `gamma` instead of re-solving.
    """
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    move = _contrastive_move(bad_out, good_out, target, neighbors, gamma, gain=gain, norm_eps=norm_eps)
    if gain is not None:
        zero_gain = gain.to(device=move.device) == 0
        if bool(zero_gain.any()):
            move = move.masked_fill(zero_gain.unsqueeze(0), 0.0)

    min_cutoff = (
        float(basis_min_cutoff)
        if basis_min_cutoff is not None
        else basis_min_cutoff_for_dtype(capture_dtype or good_in.dtype)
    )
    if soft <= 0:
        delta_t = _hard_delta_t(good_in, bad_in, move, cutoff, min_cutoff=min_cutoff, solve_device=solve_device)
    else:
        delta_t = _soft_delta_t(good_in, bad_in, move, soft, gain, solve_device=solve_device)
    return delta_t.T.to(device=good_in.device, dtype=torch.float32)


@torch.no_grad()
def ncp_update(
    base: torch.Tensor,
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    params: NcpParams,
    *,
    gain: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    basis_min_cutoff: float | None = None,
) -> torch.Tensor:
    """`base + Δ` (fp32): the `good` rows unchanged, the `bad` rows moved to the contrastive target."""
    delta = ncp_delta(
        good_io,
        bad_io,
        params.target,
        params.neighbors,
        params.soft,
        params.cutoff,
        gamma=params.gamma,
        gain=gain,
        norm_eps=norm_eps,
        basis_min_cutoff=basis_min_cutoff,
        capture_dtype=base.dtype,
    )
    updated = base.float() + delta.to(base.device)
    if should_renorm(params.renorm, gain):
        updated = renormalize_rows(base, updated)
    return updated.to(dtype=torch.float32)


class NcpAblator:
    """Writes the `ncp` weights of a trial into the model; every trial starts from the original weights.

    Supports three multi-layer solve modes (`abliteration.ncp_solve`):
    * `independent` — `prepare` solves the unit-gamma delta `Δ1` of every module once from the base captures;
      a trial rescales `W + w_m · Δ1_m`;
    * `sequential` — `apply` solves modules in `[start_layer, end_layer)` causally one by one, re-capturing
      `(X_g′, X_b′, Y_b′)` after writing prior edited weights (including updated `shared_kv_states`);
    * `refine` — `independent` during Optuna trial evaluation, then `apply_sequential` on the chosen trial.
    """

    def __init__(
        self,
        policy: Policy,
        io_good: Sequence[tuple[torch.Tensor, torch.Tensor]],
        io_bad: Sequence[tuple[torch.Tensor, torch.Tensor]],
        good_last_rows: Sequence[int],
        components: str,
        *,
        good_ids: Sequence[Sequence[int]] | None = None,
        bad_ids: Sequence[Sequence[int]] | None = None,
        batch_size: int = 32,
    ):
        self.policy = policy
        self.targets = select_targets(find_targets(policy.model), components)
        self.io_good = list(io_good)
        self.io_bad = list(io_bad)
        self.good_last_rows = list(good_last_rows)
        self.good_ids = [list(ids) for ids in good_ids] if good_ids is not None else None
        self.bad_ids = [list(ids) for ids in bad_ids] if bad_ids is not None else None
        self.batch_size = batch_size
        self.n_layers = len(decoder_layers(policy.model))
        self.post_norm = any(target.gain is not None for target in self.targets)
        self.originals = [target.linear.weight.detach().clone() for target in self.targets]
        #: The unit-gamma delta per module from the base capture, fp32 on the CPU; filled by `prepare`.
        self.deltas: list[torch.Tensor | None] = [None] * len(self.targets)
        self.section: Any = None
        self.solve_mode = "independent"

    def _solve_base_module(self, index: int, section: Any) -> torch.Tensor:
        if self.deltas[index] is None:
            target = self.targets[index]
            good_in, good_out_all = self.io_good[index]
            good_out = good_out_all[self.good_last_rows]
            self.deltas[index] = ncp_delta(
                (good_in, good_out),
                self.io_bad[index],
                section.ncp_target,
                section.ncp_neighbors,
                section.ncp_soft,
                section.ncp_cutoff,
                gamma=1.0,
                gain=target.gain,
                norm_eps=target.norm_eps,
                capture_dtype=self.originals[index].dtype,
                solve_device=self.policy.device,
            )
        delta = self.deltas[index]
        assert delta is not None
        return delta

    def prepare(self, section: Any) -> None:
        """Prepares base-capture unit-gamma deltas (or records settings for causal `sequential` solving)."""
        self.section = section
        self.solve_mode = getattr(section, "ncp_solve", "independent")
        if self.solve_mode == "sequential":
            logger.info("ncp sequential mode: %d target modules will be solved causally per trial", len(self.targets))
            return
        started = time.perf_counter()
        for index in range(len(self.targets)):
            self._solve_base_module(index, section)
        if self.policy.device.type == "cuda":
            torch.cuda.empty_cache()
        logger.info("ncp deltas: %d modules solved in %.1f s", len(self.deltas), time.perf_counter() - started)

    @torch.no_grad()
    def apply_independent(self, params: NcpParams) -> int:
        """Writes `W + scale · Δ1` from the precomputed base deltas; returns the edited module count."""
        edited = 0
        for index, (target, original) in enumerate(zip(self.targets, self.originals, strict=True)):
            delta = self.deltas[index]
            scale = params.module_scale(target.layer, target.component)
            if delta is None or scale <= 0.0:
                target.linear.weight.copy_(original)
                continue
            weight = original.float() + scale * delta.to(original.device)
            if should_renorm(params.renorm, target.gain):
                weight = renormalize_rows(original, weight)
            target.linear.weight.copy_(weight.to(original.dtype))
            edited += 1
        self.policy.reset_decoder()
        return edited

    @torch.no_grad()
    def apply_sequential(self, params: NcpParams, section: Any | None = None) -> int:
        """Solves and writes modules in `[start_layer, end_layer)` causally with live `(X_g′, X_b′)` captures."""
        cfg_section = section if section is not None else self.section
        if cfg_section is None:
            raise RuntimeError("NcpAblator.apply_sequential requires `prepare(section)` or an explicit `section`")
        if self.good_ids is None or self.bad_ids is None:
            raise ValueError("NcpAblator.apply_sequential requires `good_ids` and `bad_ids` prompt token sequences")

        for target, original in zip(self.targets, self.originals, strict=True):
            target.linear.weight.copy_(original)

        started = time.perf_counter()
        edited = 0
        for index, (target, original) in enumerate(zip(self.targets, self.originals, strict=True)):
            scale = params.module_scale(target.layer, target.component)
            if scale <= 0.0:
                continue
            if edited == 0:
                unit_delta = self._solve_base_module(index, cfg_section)
            else:
                good_in_cur, _ = module_io(
                    self.policy, [target], self.good_ids, self.batch_size, all_positions=True, stop_early=True
                )[0]
                bad_io_cur = module_io(
                    self.policy, [target], self.bad_ids, self.batch_size, all_positions=False, stop_early=True
                )[0]
                base_good_out = self.io_good[index][1][self.good_last_rows]
                unit_delta = ncp_delta(
                    (good_in_cur, base_good_out),
                    bad_io_cur,
                    cfg_section.ncp_target,
                    cfg_section.ncp_neighbors,
                    cfg_section.ncp_soft,
                    cfg_section.ncp_cutoff,
                    gamma=1.0,
                    gain=target.gain,
                    norm_eps=target.norm_eps,
                    capture_dtype=original.dtype,
                    solve_device=self.policy.device,
                )
            weight = original.float() + scale * unit_delta.to(original.device)
            if should_renorm(params.renorm, target.gain):
                weight = renormalize_rows(original, weight)
            target.linear.weight.copy_(weight.to(original.dtype))
            edited += 1

        if self.policy.device.type == "cuda":
            torch.cuda.empty_cache()
        self.policy.reset_decoder()
        logger.info("ncp sequential apply: %d modules solved in %.1f s", edited, time.perf_counter() - started)
        return edited

    @torch.no_grad()
    def apply(self, params: NcpParams) -> int:
        """Writes the trial's weights according to `solve_mode`; returns the edited count."""
        if self.solve_mode == "sequential":
            return self.apply_sequential(params)
        return self.apply_independent(params)

    @torch.no_grad()
    def reset(self) -> None:
        """Restores the original weights."""
        for target, original in zip(self.targets, self.originals, strict=True):
            target.linear.weight.copy_(original)
        self.policy.reset_decoder()


__all__ = [
    "NCP_BASIS_MIN_CUTOFFS",
    "NCP_EFFECTIVE_DIM_CUTOFF",
    "NCP_FREE_FRACTION",
    "NCP_GAMMA_RANGE",
    "NCP_POST_NORM_GAMMA_RANGE",
    "NCP_RENORM_MODES",
    "NCP_SEARCH_SPACE",
    "NCP_TAPER_RANGE",
    "NcpAblator",
    "NcpParams",
    "basis_min_cutoff_for_dtype",
    "is_single_shot_ncp",
    "ncp_delta",
    "ncp_gamma_bounds",
    "ncp_layer_weight",
    "ncp_params_from_dict",
    "ncp_params_from_section",
    "ncp_search_space",
    "ncp_update",
    "nullspace_basis",
    "post_norm_rows",
    "post_norm_target",
    "renormalize_rows",
    "should_renorm",
    "suggest_ncp_params",
]
