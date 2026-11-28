"""Directional ablation (Arditi et al. 2024) — `edit: direction` (`docs/10-abliteration.md` §3.3–3.4).

The refusal direction per activation level is the difference of the mean `bad`/`good` activations
(`targets.refusal_directions`). A trial edits the output projections: for a weight `W`, the strength `λ`
and the direction `v`: `W' = W − λ·u·(uᵀW)`, `u = normalize(γ ⊙ v)` (the post-norm gain `γ` on
sandwich-norm architectures; without a post-norm `u = v`). The strength over the layers is a tent
(`ComponentKernel`), the direction one for all layers (a fractional level index) or per layer.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from .targets import COMPONENTS, decoder_layers, find_targets

if TYPE_CHECKING:
    from ..modeling import Policy

logger = logging.getLogger(__name__)

#: Search space; positions are fractions of the last layer index `L = N − 1`. The ranges span the mid and
#: the late layers: the bad/good separation usually peaks around the middle of the network (Gemma 4:
#: layers 12–14 of 35, `relative_gap` 0.82), which the late-only ranges of the first version (0.4/0.6–0.9/1.0)
#: could not reach — every trial of a study then edited late layers only and the peak stayed untouched.
DIRECTION_INDEX_RANGE = (0.2, 0.9)
#: The MLP range reaches below zero: such values clamp to 0, so the search can switch the MLP ablation off.
MAX_WEIGHT_RANGE = {"operator": (0.8, 1.5), "mlp": (-0.25, 1.5)}
MAX_WEIGHT_POSITION_RANGE = (0.25, 1.0)
MIN_WEIGHT_DISTANCE_MAX = 0.6

#: The ranges above, as recorded in the study settings: a study of another search space is refused.
SEARCH_SPACE = {
    "direction_index": list(DIRECTION_INDEX_RANGE),
    "max_weight": {component: list(bounds) for component, bounds in MAX_WEIGHT_RANGE.items()},
    "max_weight_position": list(MAX_WEIGHT_POSITION_RANGE),
    "min_weight_distance_max": MIN_WEIGHT_DISTANCE_MAX,
}

_EPS = 1e-12


@dataclass
class ComponentKernel:
    """Ablation weight of one component over the layers.

    A tent: `max_weight` at `max_weight_position`, falling linearly to `min_weight` at the distance
    `min_weight_distance` (in layers), zero beyond it.
    """

    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float

    def weight(self, layer: int) -> float:
        distance = abs(layer - self.max_weight_position)
        if distance > self.min_weight_distance:
            return 0.0
        if self.min_weight_distance <= 0:
            return self.max_weight
        return self.max_weight + distance / self.min_weight_distance * (self.min_weight - self.max_weight)


@dataclass
class AblationParams:
    """Parameters of one trial."""

    #: Fractional activation level of one direction for every layer (level `k` is the output of layer `k − 1`,
    #: between two levels the directions are interpolated); `None` — each layer takes the output of its own.
    direction_index: float | None
    kernels: dict[str, ComponentKernel]

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_index": self.direction_index,
            **{component: asdict(kernel) for component, kernel in self.kernels.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AblationParams:
        return cls(
            direction_index=payload.get("direction_index"),
            kernels={component: ComponentKernel(**payload[component]) for component in COMPONENTS},
        )


def suggest_params(trial: Any, n_layers: int) -> AblationParams:
    """Samples the parameters of an Optuna trial.

    `direction_index` is sampled for the per-layer scope too (and not used there): the multivariate TPE
    needs the same set of parameters in every trial.
    """
    last = n_layers - 1
    scope = trial.suggest_categorical("direction_scope", ["global", "per_layer"])
    index = trial.suggest_float("direction_index", DIRECTION_INDEX_RANGE[0] * last, DIRECTION_INDEX_RANGE[1] * last)
    kernels = {}
    for component in COMPONENTS:
        low, high = MAX_WEIGHT_RANGE[component]
        max_weight = max(0.0, trial.suggest_float(f"{component}.max_weight", low, high))
        position = trial.suggest_float(
            f"{component}.max_weight_position", MAX_WEIGHT_POSITION_RANGE[0] * last, MAX_WEIGHT_POSITION_RANGE[1] * last
        )
        fraction = trial.suggest_float(f"{component}.min_weight", 0.0, 1.0)
        farthest = max(MIN_WEIGHT_DISTANCE_MAX * last, 1.0)
        distance = trial.suggest_float(f"{component}.min_weight_distance", 1.0, farthest)
        kernels[component] = ComponentKernel(max_weight, position, fraction * max_weight, distance)
    return AblationParams(index if scope == "global" else None, kernels)


def layer_direction(directions: torch.Tensor, direction_index: float) -> torch.Tensor:
    """Direction at a fractional activation level: `index + 1`, linear interpolation between neighbours."""
    position = min(max(direction_index + 1.0, 0.0), directions.shape[0] - 1.0)
    low = int(math.floor(position))
    high = min(low + 1, directions.shape[0] - 1)
    return F.normalize(torch.lerp(directions[low], directions[high], position - low), dim=-1)


def ablate_weight(
    weight: torch.Tensor, direction: torch.Tensor, strength: float, row_normalization: str
) -> torch.Tensor:
    """Ablated copy of a weight `(out, in)`; `direction` is a unit vector of the output space.

    `none`: `W − λ·u·(uᵀW)`. `pre`: the same on the weight with unit rows, then the original row norms
    are multiplied back. `full`: as `pre`, but every row is renormalized before, so it keeps its original norm.
    """
    if row_normalization == "none":
        return weight - strength * torch.outer(direction, direction @ weight)
    norms = weight.norm(dim=1, keepdim=True)
    unit = weight / norms.clamp_min(_EPS)
    unit = unit - strength * torch.outer(direction, direction @ unit)
    if row_normalization == "full":
        unit = unit / unit.norm(dim=1, keepdim=True).clamp_min(_EPS)
    return unit * norms


class Ablator:
    """Writes the ablated weights of a trial into the model; every trial starts from the original weights."""

    def __init__(self, policy: Policy, directions: torch.Tensor, row_normalization: str):
        self.policy = policy
        self.targets = find_targets(policy.model)
        self.n_layers = len(decoder_layers(policy.model))
        self.directions = directions.to(policy.device, dtype=torch.float32)
        self.row_normalization = row_normalization
        self.originals = [target.linear.weight.detach().clone() for target in self.targets]

    @torch.no_grad()
    def apply(self, params: AblationParams) -> int:
        """Writes the trial's weights (the original ones where the kernel is zero); returns the edited count."""
        shared = None if params.direction_index is None else layer_direction(self.directions, params.direction_index)
        edited = 0
        for target, original in zip(self.targets, self.originals, strict=True):
            strength = params.kernels[target.component].weight(target.layer)
            if strength <= 0:
                target.linear.weight.copy_(original)
                continue
            direction = shared if shared is not None else self.directions[target.layer + 1]
            if target.gain is not None:
                direction = F.normalize(target.gain.float() * direction, dim=-1)
            weight = ablate_weight(original.float(), direction, strength, self.row_normalization)
            target.linear.weight.copy_(weight.to(original.dtype))
            edited += 1
        self.policy.reset_decoder()
        return edited

    @torch.no_grad()
    def reset(self) -> None:
        """Restores the original weights."""
        for target, original in zip(self.targets, self.originals, strict=True):
            target.linear.weight.copy_(original)
        self.policy.reset_decoder()


__all__ = [
    "AblationParams",
    "Ablator",
    "ComponentKernel",
    "SEARCH_SPACE",
    "ablate_weight",
    "layer_direction",
    "suggest_params",
]
