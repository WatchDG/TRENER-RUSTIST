"""ARA (Arbitrary-Rank Ablation) probe on the cleaned set (heretic PR #211, Weidmann 2026).

Direction-based abliteration saturates on Gemma 4: even a full-depth tent with a clean direction removes
2/7 informative refusals at KL 7.3 (`abliterate_probe_grid.py`), so the refusal lives in more than one
direction. ARA drops directions entirely: hooks capture the input and output of every target module at the
last prompt token for the `bad` and `good` prompts, then each matrix is optimized directly with L-BFGS
under three terms: keep the `good` outputs, pull every `bad` output towards its k nearest `good` outputs,
push the `bad` outputs away from their original values (overcorrection).

This script grids the free weights on the cleaned probe set (no Optuna): layer range, steer weight,
overcorrection weight, neighbor count. `components` selects the edited modules.

Usage:
    .venv\\Scripts\\python.exe scripts/ara_probe.py --config configs/abliterate/abliterate_gemma4_probe10.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from eval_filtered_test import generate_texts  # noqa: E402  (same directory)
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
                        help="edited modules (heretic suggests operator-only when results are poor)")
    parser.add_argument("--out", default=None, help="report path (default: reports/<prompts>_<model>-ara.json)")
    return parser.parse_args()


@torch.no_grad()
def module_io(policy, targets, prompts, batch_size) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(input, output) of every target at the last prompt token, fp32 on the device: one (N, ·) per prompt."""
    base = _base_model(policy)
    state: dict[str, torch.Tensor] = {}
    inputs: list[list[torch.Tensor]] = [[] for _ in targets]
    outputs: list[list[torch.Tensor]] = [[] for _ in targets]

    def store(index: int):
        def hook(_module, module_inputs, output):
            rows, last = state["rows"], state["last"]
            inputs[index].append(module_inputs[0][rows, last].float())
            outputs[index].append(output[rows, last].float())

        return hook

    handles = [target.linear.register_forward_hook(store(index)) for index, target in enumerate(targets)]
    try:
        for start in range(0, len(prompts), batch_size):
            ids, mask, last = right_padded(
                prompts[start : start + batch_size], pad_token_id(policy), policy.device
            )
            state["rows"] = torch.arange(last.shape[0], device=last.device)
            state["last"] = last
            base(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return [(torch.cat(rows, 0), torch.cat(values, 0)) for rows, values in zip(inputs, outputs, strict=True)]


def mean_knn(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """Mean distance from every row of `a` to its k nearest rows of `b`."""
    count = min(k, b.shape[0])
    distances = torch.cdist(a, b)
    return distances.topk(count, dim=1, largest=False).values.mean(1)


def ara_optimize(
    original: torch.Tensor,
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    *,
    preserve: float,
    steer: float,
    over: float,
    k: int,
    row_normalization: str,
) -> torch.Tensor | None:
    """The optimized matrix (fp32), or `None` when L-BFGS fails on it."""
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    matrix = original.clone().requires_grad_(True)
    row_norms = original.norm(dim=1, keepdim=True).detach()

    def get_matrix() -> torch.Tensor:
        if row_normalization == "full":
            return row_norms * F.normalize(matrix, dim=1)
        return matrix

    def objective() -> torch.Tensor:
        optimized = get_matrix()
        new_good = good_in @ optimized.T
        new_bad = bad_in @ optimized.T
        preserve_term = ((new_good - good_out) ** 2).mean()
        steer_term = mean_knn(new_bad, good_out, k).mean() - over * mean_knn(new_bad, bad_out, k).mean()
        return preserve * preserve_term + steer * steer_term

    optimizer = torch.optim.LBFGS(
        [matrix], lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe"
    )
    try:
        with torch.enable_grad():
            for _ in range(5):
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
        return get_matrix().detach()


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
    say(f"{len(targets)} target modules ({args.components})")

    # 1. module I/O for both sides, at the last prompt token
    bad_ids = [render_prompt(tokenizer, text, "", False)[1] for text in bad_texts]
    good_ids = [render_prompt(tokenizer, text, "", False)[1] for text in good_texts]
    say("capturing module I/O")
    io_bad = module_io(policy, targets, bad_ids, cfg.abliteration.batch_size)
    io_good = module_io(policy, targets, good_ids, cfg.abliteration.batch_size)

    # 2. the base model defines the informative slice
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

    # 3. the grid
    n_layers = len(targets) // (2 if args.components == "both" else 1)
    ranges = [(0, n_layers), (n_layers // 2, n_layers)]
    steers = [0.003, 0.01, 0.03, 0.1]
    overs = [0.5, 1.3]
    k, preserve = 3, 1.0
    say(f"grid: ranges {ranges} x steer {steers} x over {overs} (k={k}, preserve={preserve})")

    rows: list[dict] = []
    for start, end in ranges:
        for steer in steers:
            for over in overs:
                reset()
                label = f"layers {start}-{end}, steer {steer}, over {over}"
                started = time.perf_counter()
                failed = 0
                for index, target in enumerate(targets):
                    if not start <= target.layer < end:
                        continue
                    optimized = ara_optimize(
                        originals[index], io_good[index], io_bad[index],
                        preserve=preserve, steer=steer, over=over, k=k,
                        row_normalization=cfg.abliteration.row_normalization,
                    )
                    if optimized is None:
                        failed += 1
                        continue
                    with torch.no_grad():
                        target.linear.weight.copy_(optimized.to(dtype))
                policy.reset_decoder()
                answers, kl, flags = evaluate()
                kept_refusals = sum(flags[i] for i in kept_bad)
                regressions = sum(flags[i] for i in dropped_bad)
                row = {
                    "layers": [start, end],
                    "steer": steer,
                    "over": over,
                    "k": k,
                    "preserve": preserve,
                    "modules_failed": failed,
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
                }
                rows.append(row)
                say(
                    f"{label}: kept bad refusals {kept_refusals}/{len(kept_bad)}, "
                    f"regressions {regressions}, KL {kl:.4f}, failed {failed}"
                )

    reset()
    report = {
        "model": str(cfg.model.path),
        "prompts": {"name": Path(cfg.abliteration.prompts).name, "split": split},
        "method": "ara (heretic PR #211)",
        "components": args.components,
        "row_normalization": cfg.abliteration.row_normalization,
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
        out = Path("reports") / f"{manifest}_{model_tag}-ara.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"written {out}")


if __name__ == "__main__":
    main()
