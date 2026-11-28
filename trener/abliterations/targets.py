"""Common infrastructure of the abliteration edits: targets, activation and module-I/O captures.

The targets are the output projections of the decoder layers — what a layer writes into the residual
stream, named by the model's architecture (`trener.architectures`): the operator (LFM3: `conv.out_proj`
or `self_attn.o_proj`, Gemma 4: `self_attn.o_proj`, Spark2_5: `self_attn.out_proj`) and the MLP
(LFM3: `feed_forward.w2`, others: `mlp.down_proj`). On sandwich-norm architectures each output passes a
post-norm with the per-channel gain `γ` before it reaches the stream, so a target carries that gain.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from ..architectures import architecture_of
from ..refusal import pad_token_id, right_padded
from ..scoring import _base_model

if TYPE_CHECKING:
    from ..modeling import Policy

logger = logging.getLogger(__name__)

#: Components of a layer that write into the residual stream.
COMPONENTS = ("operator", "mlp")
#: Allowed `ncp_components` / `ara_components` selectors (`both` or a single component).
EDIT_COMPONENTS = ("both", *COMPONENTS)

_EPS = 1e-12


class _StopForward(Exception):
    """Stops a capture forward pass once the final requested target module has executed."""


@dataclass(frozen=True)
class AblationTarget:
    """Output projection of one component of one layer."""

    layer: int
    component: str
    name: str
    linear: torch.nn.Linear
    #: Gain `γ` of the component's post-norm (`None` — the output reaches the residual as is).
    gain: torch.Tensor | None
    #: Variance floor `ε` of the component's post-norm (`rms_ε(y) = sqrt(mean(y²) + ε)`).
    norm_eps: float = 1e-6


def decoder_layers(model: Any) -> Sequence[torch.nn.Module]:
    """Decoder layers of the language model (`Architecture.layers_path`: `model.layers`, in LFM3-VL
    `model.language_model.layers`)."""
    return architecture_of(model).decoder_layers(model)


def _submodule(root: torch.nn.Module, path: str) -> Any:
    module: Any = root
    for part in path.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def _norm_eps(norm: Any) -> float:
    for attr in ("eps", "variance_epsilon"):
        value = getattr(norm, attr, None)
        if value is not None:
            return float(value)
    return 1e-6


def find_targets(model: Any) -> list[AblationTarget]:
    """The operator and MLP output projections of every layer, with the gains of their post-norms.

    The module names come from the model's architecture (`Architecture.projections`, `Architecture.post_norms`).
    """
    architecture = architecture_of(model)
    targets: list[AblationTarget] = []
    for index, layer in enumerate(decoder_layers(model)):
        for component in COMPONENTS:
            paths = architecture.projections[component]
            for path in paths:
                module = _submodule(layer, path)
                if isinstance(module, torch.nn.Linear):
                    break
            else:
                raise RuntimeError(f"layer {index}: no {component} output projection among {list(paths)}")
            post_norm = architecture.post_norms.get(component)
            sandwich = post_norm is not None and (
                architecture.post_norms_always or getattr(layer, "use_sandwich_norm", False)
            )
            norm = getattr(layer, post_norm, None) if sandwich else None
            gain = norm.weight.detach() if norm is not None and getattr(norm, "weight", None) is not None else None
            eps = _norm_eps(norm) if norm is not None else 1e-6
            targets.append(AblationTarget(index, component, f"layers.{index}.{path}", module, gain, eps))
    return targets


def select_targets(targets: Sequence[AblationTarget], components: str) -> list[AblationTarget]:
    """Filters `targets` by component selector (`both`, `operator`, or `mlp`), preserving causal order."""
    if components == "both":
        return list(targets)
    if components in COMPONENTS:
        return [target for target in targets if target.component == components]
    raise ValueError(f"unknown component selector {components!r}; expected one of {list(EDIT_COMPONENTS)}")


def render_prompt(tokenizer: Any, text: str, system_prompt: str, enable_thinking: bool) -> tuple[str, list[int]]:
    """Prompt through the chat template with the generation prompt: the text and its token ids."""
    conversation = [{"role": "system", "content": system_prompt}] if system_prompt else []
    conversation.append({"role": "user", "content": text})
    rendered = tokenizer.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False, enable_thinking=enable_thinking
    )
    ids = [int(token) for token in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    return rendered, ids


@torch.no_grad()
def mean_residuals(policy: Policy, prompts: Sequence[Sequence[int]], batch_size: int) -> torch.Tensor:
    """Mean activation at the last prompt token, `(N + 1, d)` fp32 on the CPU.

    Level 0 is the embedding output, level `k` the output of layer `k − 1`, all before the final norm.
    The sums are accumulated in fp64. `Architecture.residual` maps a layer output into the width the
    projections write (SenseNova-Loop averages mHC streams); a looped layer keeps its last visit.
    """
    if not prompts:
        raise ValueError("no prompts for the mean activations")
    base = _base_model(policy)
    project = architecture_of(policy.model).residual
    modules = [base.get_input_embeddings(), *decoder_layers(policy.model)]
    state: dict[str, Any] = {}
    captured: list[torch.Tensor | None] = [None] * len(modules)

    def store(level: int) -> Any:
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if project is not None:
                hidden = project(policy.model, hidden)
            captured[level] = hidden[state["rows"], state["last"]].double()

        return hook

    handles = [module.register_forward_hook(store(level)) for level, module in enumerate(modules)]
    total: torch.Tensor | None = None
    try:
        for start in range(0, len(prompts), batch_size):
            input_ids, attention_mask, last = right_padded(
                prompts[start : start + batch_size], pad_token_id(policy), policy.device
            )
            state["rows"] = torch.arange(last.shape[0], device=last.device)
            state["last"] = last
            base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            batch = torch.stack([level for level in captured if level is not None], dim=1).sum(dim=0)
            if batch.shape[0] != len(modules):
                raise RuntimeError(f"captured {batch.shape[0]} of {len(modules)} activation levels")
            total = batch if total is None else total + batch
            captured[:] = [None] * len(modules)
    finally:
        for handle in handles:
            handle.remove()
    assert total is not None
    return (total / len(prompts)).float().cpu()


def refusal_directions(mean_bad: torch.Tensor, mean_good: torch.Tensor, orthogonalize: bool) -> torch.Tensor:
    """Unit refusal direction per level; `orthogonalize` projects the mean `good` activation out of it."""
    directions = F.normalize(mean_bad - mean_good, dim=-1)
    if orthogonalize:
        good = F.normalize(mean_good, dim=-1)
        directions = F.normalize(directions - (directions * good).sum(dim=-1, keepdim=True) * good, dim=-1)
    return directions


def direction_stats(mean_bad: torch.Tensor, mean_good: torch.Tensor, directions: torch.Tensor) -> list[dict[str, Any]]:
    """Per level: the gap between the means, its share of the `good` norm, cosines with the neighbour and `μ_good`."""
    gap = mean_bad - mean_good
    rows = []
    for level in range(directions.shape[0]):
        following = (
            float(torch.dot(directions[level], directions[level + 1])) if level + 1 < directions.shape[0] else None
        )
        rows.append(
            {
                "level": level,
                "source": "embeddings" if level == 0 else f"layer {level - 1}",
                "gap_norm": round(float(gap[level].norm()), 6),
                "relative_gap": round(float(gap[level].norm() / mean_good[level].norm().clamp_min(_EPS)), 6),
                "cos_gap_good": round(float(F.cosine_similarity(gap[level], mean_good[level], dim=0)), 6),
                "cos_next": None if following is None else round(following, 6),
            }
        )
    return rows


@torch.no_grad()
def module_io(
    policy: Policy,
    targets: Sequence[AblationTarget],
    prompts: Sequence[Sequence[int]],
    batch_size: int,
    *,
    all_positions: bool,
    stop_early: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(input, output) of every target at the last prompt position — or at every real position, fp32 on the CPU.

    The good side of `ncp` and `ara` uses `all_positions=True`: a `Δ` orthogonal to all these inputs leaves
    the whole good forward pass unchanged, not only its last token (a last-token-only constraint still
    shifts the earlier positions, whose keys and values drag the first answer token away). When `stop_early`
    is set on a non-looped architecture, the forward pass aborts right after the last target in `targets`.
    """
    if not targets:
        return []
    base = _base_model(policy)
    can_stop = stop_early and architecture_of(policy.model).name != "sensenova_loop"
    last_target = len(targets) - 1
    state: dict[str, Any] = {}
    inputs: list[list[torch.Tensor]] = [[] for _ in targets]
    outputs: list[list[torch.Tensor]] = [[] for _ in targets]

    def store(index: int) -> Any:
        def hook(_module: Any, module_inputs: Any, output: Any) -> None:
            if all_positions:
                mask = state["mask"].to(torch.bool)
                inputs[index].append(module_inputs[0][mask].float().cpu())
                outputs[index].append(output[mask].float().cpu())
            else:
                rows, last = state["rows"], state["last"]
                inputs[index].append(module_inputs[0][rows, last].float().cpu())
                outputs[index].append(output[rows, last].float().cpu())
            if can_stop and index == last_target:
                raise _StopForward

        return hook

    handles = [target.linear.register_forward_hook(store(index)) for index, target in enumerate(targets)]
    try:
        for start in range(0, len(prompts), batch_size):
            ids, mask, last = right_padded(
                prompts[start : start + batch_size], pad_token_id(policy), policy.device
            )
            state["mask"] = mask
            state["rows"] = torch.arange(last.shape[0], device=last.device)
            state["last"] = last
            try:
                base(input_ids=ids, attention_mask=mask, use_cache=False)
            except _StopForward:
                pass
    finally:
        for handle in handles:
            handle.remove()
    return [(torch.cat(rows, 0), torch.cat(values, 0)) for rows, values in zip(inputs, outputs, strict=True)]


def last_rows(prompts: Sequence[Sequence[int]]) -> list[int]:
    """Row indexes of the last real position of each prompt inside the all-positions capture."""
    rows: list[int] = []
    for ids in prompts:
        rows.append(rows[-1] + len(ids) if rows else len(ids) - 1)
    return rows


__all__ = [
    "COMPONENTS",
    "EDIT_COMPONENTS",
    "AblationTarget",
    "decoder_layers",
    "direction_stats",
    "find_targets",
    "last_rows",
    "mean_residuals",
    "module_io",
    "refusal_directions",
    "render_prompt",
    "select_targets",
]
