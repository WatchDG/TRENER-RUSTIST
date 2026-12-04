"""Arbitrary-Rank Ablation — `edit: ara` (heretic PR #211, Weidmann 2026).

No refusal directions: forward hooks capture the input and output of every target module at the last
prompt position of the `bad` and the `good` prompts, and each module's weight is optimized directly with
L-BFGS under a three-term objective:

* preserve — the outputs for the `good` prompts change as little as possible;
* steer — every `bad` output is pulled towards the mean of its `k` nearest `good` outputs;
* overcorrect — the `bad` outputs are pushed away from their original values, which together with the
  pull overcorrects away from the original residuals.

Unlike heretic, the good side here is constrained at **every real position** of the good prompts
(`targets.module_io(all_positions=True)`), for the same reason as in `ncp`: a last-token-only capture lets
the earlier positions drift and drag the first answer token away.

The optimize is not linear in the move (unlike `ncp`), so every trial re-solves; L-BFGS converges in a few
outer steps, but the solve dominates the trial time.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch

from .targets import decoder_layers, find_targets, select_targets

if TYPE_CHECKING:
    from ..modeling import Policy

logger = logging.getLogger(__name__)

#: The sampled ranges of the `ara` edit (`suggest_ara_params`).
ARA_SEARCH_SPACE = {
    "gamma_free": None,  # no move strength: the objective is weighted directly
    "start_layer": [0, "n_layers // 2"],
    "end_layer": ["n_layers // 2 + 1", "n_layers"],
}


@dataclass(frozen=True)
class AraParams:
    """Parameters of one `ara` trial."""

    #: First edited layer (inclusive).
    start_layer: int
    #: Last edited layer (exclusive).
    end_layer: int
    #: Weight of the preserve-good term (fixed by the config).
    preserve: float
    #: Weight of the steer term (fixed by the config).
    steer: float
    #: Overcorrection weight, relative to the pull (fixed by the config).
    overcorrect: float
    #: Neighbors of the k-nearest-good terms (fixed by the config).
    neighbors: int
    #: Outer L-BFGS steps per module (fixed by the config).
    steps: int
    #: Edited components: `both` (operator and MLP), `operator`, or `mlp`.
    components: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def suggest_ara_params(trial: Any, n_layers: int, section: Any) -> AraParams:
    """Samples the free parameters of an `ara` trial: the layer range.

    The objective weights (`ara_preserve`, `ara_steer`, `ara_overcorrect`), the neighbor count, the steps
    and the components come from the config: they change what the trials compare, so they are study
    settings, not sampled. heretic tunes the steer weight per model by hand (a log range around
    1e-4…1e-1); a config change of it opens a new study, which is the safe way to grid it.
    """
    start = trial.suggest_int("start_layer", 0, n_layers // 2)
    end = trial.suggest_int("end_layer", n_layers // 2 + 1, n_layers)
    return AraParams(
        start_layer=start,
        end_layer=end,
        preserve=section.ara_preserve,
        steer=section.ara_steer,
        overcorrect=section.ara_overcorrect,
        neighbors=section.ara_neighbors,
        steps=section.ara_steps,
        components=section.ara_components,
    )


def ara_params_from_dict(payload: dict[str, Any]) -> AraParams:
    """Rebuilds trial parameters stored by `AraParams.to_dict` (the study's `user_attrs`)."""
    return AraParams(
        start_layer=payload["start_layer"],
        end_layer=payload["end_layer"],
        preserve=payload["preserve"],
        steer=payload["steer"],
        overcorrect=payload["overcorrect"],
        neighbors=payload["neighbors"],
        steps=payload["steps"],
        components=payload["components"],
    )


def _mean_knn(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """Mean distance from every row of `a` to its k nearest rows of `b` (heretic's `mean_distances_to_knn`)."""
    count = min(k, b.shape[0])
    distances = torch.cdist(a, b)
    return distances.topk(count, dim=1, largest=False).values.mean(1)


def _ara_objective(
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    params: AraParams,
    matrix: torch.Tensor,
) -> torch.Tensor:
    """The three-term objective of heretic's ARA, evaluated on the captured I/O and the current matrix."""
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    new_good = good_in @ matrix.T
    new_bad = bad_in @ matrix.T
    preserve_term = ((new_good - good_out) ** 2).mean()
    steer_term = _mean_knn(new_bad, good_out, params.neighbors).mean() - params.overcorrect * _mean_knn(
        new_bad, bad_out, params.neighbors
    ).mean()
    return params.preserve * preserve_term + params.steer * steer_term


def ara_optimize(
    base: torch.Tensor,
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    params: AraParams,
) -> torch.Tensor | None:
    """The optimized matrix (fp32), or `None` when L-BFGS fails on it (Windows line-search quirk).

    Following heretic: `LBFGS(lr=1, max_iter=20, history_size=10, strong_wolfe)`, `params.steps` outer
    steps, gradients freed afterwards. The matrix is optimized as is (heretic's row-norm preservation
    reparameterization broke the objective landscape on our models; `row_normalization` of the config is
    not applied here — ARA finds its own magnitudes).
    """
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    if good_in.shape[0] != good_out.shape[0]:
        raise ValueError(
            "ara good capture shape mismatch: "
            f"input {tuple(good_in.shape)}, output {tuple(good_out.shape)} — both must cover the same positions"
        )
    if bad_in.shape[0] != bad_out.shape[0]:
        raise ValueError(
            "ara bad capture shape mismatch: "
            f"input {tuple(bad_in.shape)}, output {tuple(bad_out.shape)} — both must cover the same positions"
        )
    matrix = base.clone().requires_grad_(True)

    def objective() -> torch.Tensor:
        return _ara_objective((good_in, good_out), (bad_in, bad_out), params, matrix)

    optimizer = torch.optim.LBFGS([matrix], lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe")
    try:
        with torch.enable_grad():
            for _ in range(params.steps):

                def closure() -> torch.Tensor:
                    optimizer.zero_grad()
                    loss = objective()
                    loss.backward()
                    return loss

                optimizer.step(closure)
    except (IndexError, RuntimeError):
        return None
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        return matrix.detach()


class AraAblator:
    """Writes the `ara` weights of a trial into the model; every trial starts from the original weights.

    Holds the captured module I/O of the contrast sides (the good side at every real position, the bad side
    at the last prompt position) and optimizes each module in the trial's layer range with L-BFGS.
    """

    def __init__(
        self,
        policy: Policy,
        io_good: Sequence[tuple[torch.Tensor, torch.Tensor]],
        io_bad: Sequence[tuple[torch.Tensor, torch.Tensor]],
        good_last_rows: Sequence[int],
        components: str,
    ):
        self.policy = policy
        self.targets = select_targets(find_targets(policy.model), components)
        self.io_good = list(io_good)
        self.io_bad = list(io_bad)
        self.good_last_rows = list(good_last_rows)
        self.n_layers = len(decoder_layers(policy.model))
        self.originals = [target.linear.weight.detach().clone() for target in self.targets]

    def prepare(self, section: Any) -> None:  # noqa: ARG002 (kept for pipeline symmetry with `NcpAblator`)
        """No precomputation: the L-BFGS solve is not linear in the move, so every trial re-solves."""

    @torch.no_grad()
    def apply(self, params: AraParams) -> int:
        """Optimizes and writes the trial's weights; returns the edited count.

        Failed modules keep their original weights.
        """
        edited = 0
        failed = 0
        started = time.perf_counter()
        for index, (target, original) in enumerate(zip(self.targets, self.originals, strict=True)):
            if not params.start_layer <= target.layer < params.end_layer:
                target.linear.weight.copy_(original)
                continue
            good_in, good_out = self.io_good[index]
            optimized = ara_optimize(
                original.float(),
                (good_in.to(original.device), good_out.to(original.device)),
                tuple(part.to(original.device) for part in self.io_bad[index]),
                params,
            )
            if optimized is None:
                failed += 1
                target.linear.weight.copy_(original)
                continue
            target.linear.weight.copy_(optimized.to(original.dtype))
            edited += 1
        self.policy.reset_decoder()
        if failed:
            logger.warning("ara: %d of %d module solves failed", failed, edited + failed)
        logger.debug("ara apply: %d modules in %.1f s", edited, time.perf_counter() - started)
        return edited

    @torch.no_grad()
    def reset(self) -> None:
        """Restores the original weights."""
        for target, original in zip(self.targets, self.originals, strict=True):
            target.linear.weight.copy_(original)
        self.policy.reset_decoder()


__all__ = [
    "ARA_SEARCH_SPACE",
    "AraAblator",
    "AraParams",
    "ara_optimize",
    "ara_params_from_dict",
    "suggest_ara_params",
]
