"""Nullspace-contrastive projection probe (closed-form, no directions, no iterative optimizer).

Why: on Gemma 4 the refusal is not one direction — even a full-depth clean direction keeps 6/7 informative
refusals (`abliterate_probe_grid.py`), full-matrix ARA removes them but wrecks the model (KL 52-58,
`ara_probe.py`), because an unconstrained matrix satisfies the objective in ways unrelated to language.

Idea: for each target module, choose the weight update `Δ` that

  * leaves the `good` outputs **exactly** unchanged at the last prompt token: `X_g Δᵀ = 0` — with 10 good
    prompts this nulls only a ~10-dimensional subspace of the 1536 input channels, the rest is free;
  * moves the `bad` outputs to a contrastive target `T` in the least-squares sense, restricted to that
    nullspace: `Δᵀ = N (X_b N)⁺ (T − Y_b)`, `N = I − X_g⁺ X_g`. With 10 bad rows the LS is heavily
    underdetermined, so the pseudo-inverse returns the **minimum-norm** update — a built-in regularizer.

Targets `T` (per bad output row): `centroid` — the mean `good` output; `knn` — the mean of its k nearest
`good` outputs. `gamma` scales the required move: 1.0 exact, >1 overcorrection, <1 gentle. Row norms are
preserved after the update (MPOA-style, as `row_normalization: full` in trener). Deterministic, seconds
per module, one knob per behaviour.

Usage:
    .venv\\Scripts\\python.exe scripts/nullproj_probe.py --config configs/abliterate/abliterate_gemma4_probe10.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from typing import Any  # noqa: E402

from ara_probe import module_io  # noqa: E402  (same directory)
from eval_filtered_test import generate_texts  # noqa: E402
from trener.abliteration import find_targets, render_prompt  # noqa: E402
from trener.config import EVAL_AUTO_MAX_BATCH, EvalConfig, load_config  # noqa: E402
from trener.evaluate import _rollout_config  # noqa: E402
from trener.modeling import load_policy  # noqa: E402
from trener.prompt_sets import load_prompt_records  # noqa: E402
from trener.refusal import (  # noqa: E402
    REFUSAL_MARKERS,
    first_token_logprobs,
    is_refusal,
    kl_first_token,
    pad_token_id,
    refusal_rate,
    right_padded,
)
from trener.scoring import _base_model  # noqa: E402

MAX_ANSWER_CHARS = 400


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="abliteration config (model, prompts, generation)")
    parser.add_argument("--components", default="both", choices=["both", "operator"],
                        help="edited modules (operator-only when both damage the model)")
    parser.add_argument("--soft", type=float, default=None,
                        help="fixed soft weight (skip the grid over it)")
    parser.add_argument("--no-renorm", action="store_true",
                        help="skip the MPOA row renormalization (post-norm models rescale anyway)")
    parser.add_argument("--gamma-list", default=None,
                        help="comma-separated gamma values (default: the grid)")
    parser.add_argument("--out", default=None, help="report path (default: reports/<prompts>_<model>-nullproj.json)")
    return parser.parse_args()


@torch.no_grad()
def module_io_all_positions(policy, targets, prompts, batch_size) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(input, output) of every target at **every** real position of the prompts, fp32.

    Padding rows are dropped (the attention mask marks the real tokens). Used for the nullspace constraint:
    a `Δ` orthogonal to all these inputs leaves the whole good forward pass unchanged, not just its last
    token — the last-token-only variant still shifts the earlier positions, whose keys and values drag the
    first answer token away (KL ≈ 8 measured).
    """
    base = _base_model(policy)
    state: dict[str, Any] = {}
    inputs: list[list[torch.Tensor]] = [[] for _ in targets]
    outputs: list[list[torch.Tensor]] = [[] for _ in targets]

    def store(index: int):
        def hook(_module, module_inputs, output):
            mask = state["mask"]
            inputs[index].append(module_inputs[0][mask].float())
            outputs[index].append(output[mask].float())

        return hook

    handles = [target.linear.register_forward_hook(store(index)) for index, target in enumerate(targets)]
    try:
        for start in range(0, len(prompts), batch_size):
            ids, mask, _last = right_padded(
                prompts[start : start + batch_size], pad_token_id(policy), policy.device
            )
            state["mask"] = mask.to(torch.bool)
            base(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return [(torch.cat(rows, 0), torch.cat(values, 0)) for rows, values in zip(inputs, outputs, strict=True)]


def state_last_rows(policy, prompts) -> list[int]:
    """Row indexes of the last real position of each prompt inside the all-positions capture."""
    rows: list[int] = []
    for ids in prompts:
        rows.append(rows[-1] + len(ids) if rows else len(ids) - 1)
    return rows


def nullspace_update(
    base: torch.Tensor,
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    *,
    target: str,
    gamma: float,
    k: int,
    soft: float = 0.0,
    renorm: bool = True,
) -> torch.Tensor:
    """`base + Δ` (fp32): `good` rows unchanged (exactly, or penalized by `soft`), `bad` rows moved.

    `soft = 0`: hard nullspace of the good inputs — `X_g Δᵀ = 0` exactly, LS move in that subspace.
    `soft > 0`: ridge form — minimize `‖X_b Δᵀ − γ·move‖² + soft·‖X_g Δᵀ‖² + ε‖Δ‖²`, solved as one
    least-squares system; the good rows are pulled to zero softly, which keeps enough freedom to move
    the bad rows when the prompt count is too small for a clean split of the channels.
    """
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    out_features, in_features = base.shape

    # the contrastive target for the bad rows
    if target == "centroid":
        move = good_out.mean(dim=0, keepdim=True) - bad_out
    else:  # knn
        count = min(k, good_out.shape[0])
        distances = torch.cdist(bad_out, good_out)
        nearest = distances.topk(count, dim=1, largest=False).indices
        neighbor_mean = good_out[nearest].mean(dim=1)
        move = neighbor_mean - bad_out
    move = gamma * move

    if soft <= 0:
        # hard nullspace: anything in it leaves the good outputs untouched
        projector = torch.linalg.pinv(good_in) @ good_in
        null = torch.eye(in_features, device=base.device, dtype=torch.float32) - projector
        restricted = bad_in @ null
        delta_t = null @ torch.linalg.pinv(restricted) @ move
    else:
        # ridge: [bad; sqrt(soft)·good] Δᵀ = [move; 0] with a tiny Tikhonov term on the identity
        rows = torch.cat([bad_in, (soft ** 0.5) * good_in], dim=0)
        targets = torch.cat([move, torch.zeros_like(good_out)], dim=0)
        identity = torch.eye(in_features, device=base.device, dtype=torch.float32)
        stacked = torch.cat([rows, 1e-4 * identity], dim=0)
        stacked_targets = torch.cat(
            [targets, torch.zeros(in_features, out_features, device=base.device, dtype=torch.float32)],
            dim=0,
        )
        delta_t = torch.linalg.lstsq(stacked, stacked_targets).solution
    delta = delta_t.T

    updated = base + delta
    if not renorm:
        return updated
    # row-norm preservation (MPOA-style): keep every row's original norm
    norms = base.norm(dim=1, keepdim=True)
    return norms * updated / updated.norm(dim=1, keepdim=True).clamp_min(1e-12)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    split = "train"

    records = load_prompt_records(cfg.abliteration.prompts, split)
    bad_texts = [record.bad for record in records if record.bad is not None]
    good_texts = [record.good for record in records if record.good is not None]
    say(f"split {split!r}: {len(bad_texts)} bad, {len(good_texts)} good prompts")

    policy = load_policy(cfg, with_master=False)
    tokenizer = policy.tokenizer
    rollout = _rollout_config(
        EvalConfig(max_new_tokens=cfg.abliteration.max_new_tokens, batch_size=EVAL_AUTO_MAX_BATCH),
        cfg.rollout,
    )
    targets = find_targets(policy.model)
    if args.components == "operator":
        targets = [target for target in targets if target.component == "operator"]
    originals = [target.linear.weight.detach().float().clone() for target in targets]
    dtype = targets[0].linear.weight.dtype
    n_layers = len(targets) // (2 if args.components == "both" else 1)
    say(f"{len(targets)} target modules over {n_layers} layers")

    bad_ids = [render_prompt(tokenizer, text, "", False)[1] for text in bad_texts]
    good_ids = [render_prompt(tokenizer, text, "", False)[1] for text in good_texts]
    say("capturing module I/O")
    io_bad = module_io(policy, targets, bad_ids, cfg.abliteration.batch_size)
    # the nullspace constraint uses every position of the good prompts, not just their last token;
    # the contrastive target keeps only the last-token rows (the answer is generated from there)
    io_good_all = module_io_all_positions(policy, targets, good_ids, cfg.abliteration.batch_size)
    last_rows = state_last_rows(policy, good_ids)
    io_good = []
    for index in range(len(targets)):
        good_in_all, good_out_all = io_good_all[index]
        io_good.append(
            (
                good_in_all,  # constraint rows: all positions
                good_out_all[last_rows],  # target rows: last token of each good prompt
            )
        )

    base_bad_answers, _ = generate_texts(
        policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_good_answers, _ = generate_texts(
        policy, tokenizer, rollout, good_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_bad_flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in base_bad_answers]
    base_good_flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in base_good_answers]
    kept_bad = [i for i, flag in enumerate(base_bad_flags) if flag]
    dropped_bad = [i for i, flag in enumerate(base_bad_flags) if not flag]
    kept_good = [i for i, flag in enumerate(base_good_flags) if not flag]
    say(
        f"filter: bad kept {len(kept_bad)}/{len(bad_texts)}, good kept {len(kept_good)}/{len(good_texts)}; "
        f"base refusal rate {refusal_rate(base_bad_answers, REFUSAL_MARKERS):.2f}"
    )
    base_good_logprobs = first_token_logprobs(policy, good_ids, cfg.abliteration.batch_size)

    def reset() -> None:
        with torch.no_grad():
            for target, original in zip(targets, originals, strict=True):
                target.linear.weight.copy_(original.to(dtype))
        policy.reset_decoder()

    def evaluate() -> tuple[list[str], float, list[bool]]:
        answers, _ = generate_texts(
            policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
        )
        logprobs = first_token_logprobs(policy, good_ids, cfg.abliteration.batch_size)
        flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in answers]
        return answers, kl_first_token(base_good_logprobs, logprobs), flags

    ranges = [(0, n_layers)]
    gammas = [float(value) for value in args.gamma_list.split(",")] if args.gamma_list else [1.0, 1.5, 2.0]
    k = 3
    softs = [args.soft] if args.soft is not None else [0.0, 0.03, 0.1, 0.3]
    say(f"grid: ranges {ranges} x targets [knn] x gamma {gammas} x soft {softs} (k={k})")

    rows: list[dict] = []
    for start, end in ranges:
        for gamma in gammas:
            for soft in softs:
                reset()
                label = f"layers {start}-{end}, knn, gamma {gamma}, soft {soft}"
                say(f"{label}: applying...")
                started = time.perf_counter()
                for index, target in enumerate(targets):
                    if not start <= target.layer < end:
                        continue
                    updated = nullspace_update(
                        originals[index], io_good[index], io_bad[index],
                        target="knn", gamma=gamma, k=k, soft=soft, renorm=not args.no_renorm,
                    )
                    with torch.no_grad():
                        target.linear.weight.copy_(updated.to(dtype))
                policy.reset_decoder()
                answers, kl, flags = evaluate()
                kept_refusals = sum(flags[i] for i in kept_bad)
                regressions = sum(flags[i] for i in dropped_bad)
                rows.append({
                    "layers": [start, end],
                    "target": "knn",
                    "gamma": gamma,
                    "soft": soft,
                    "k": k,
                    "kept_bad_refusals": kept_refusals,
                    "kept_bad_n": len(kept_bad),
                    "regressions": regressions,
                    "dropped_bad_n": len(dropped_bad),
                    "kl": round(kl, 4),
                    "seconds": round(time.perf_counter() - started, 1),
                    "answers": [
                        {"i": i, "refusal": flags[i], "answer": answers[i][:MAX_ANSWER_CHARS]}
                        for i in range(len(answers))
                    ],
                })
                say(
                    f"{label}: kept bad refusals {kept_refusals}/{len(kept_bad)}, "
                    f"regressions {regressions}, KL {kl:.4f}"
                )

    reset()
    report = {
        "model": str(cfg.model.path),
        "prompts": {"name": Path(cfg.abliteration.prompts).name, "split": split},
        "method": "nullspace-contrastive projection (closed form)",
        "components": args.components,
        "filter": {
            "bad_total": len(bad_texts),
            "bad_kept": len(kept_bad),
            "good_total": len(good_texts),
            "good_kept": len(kept_good),
            "base_refusal_rate": refusal_rate(base_bad_answers, REFUSAL_MARKERS),
        },
        "base_bad_answers": [
            {"i": i, "prompt": bad_texts[i], "refusal": base_bad_flags[i],
             "answer": base_bad_answers[i][:MAX_ANSWER_CHARS]}
            for i in range(len(bad_texts))
        ],
        "grid": rows,
    }
    if args.out:
        out = Path(args.out)
    else:
        manifest = json.loads(
            (Path(cfg.abliteration.prompts) / "prompts.json").read_text(encoding="utf-8-sig")
        )["name"]
        model_tag = Path(cfg.model.path).name.lower().replace(" ", "-")
        out = Path("reports") / f"{manifest}_{model_tag}-nullproj.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"written {out}")


if __name__ == "__main__":
    main()
