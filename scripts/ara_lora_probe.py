"""ARA probe with the LoRA formulation of the merged heretic implementation (v2, `modifiers/ara.py`).

The full-matrix ARA of the draft (#211) removes all refusals on Gemma 4 but wrecks the model (KL 52-58,
`ara_probe.py`): an unconstrained matrix optimizes the three objective terms into directions that have
nothing to do with language. The merged heretic version constrains the edit to a LoRA update
`W_eff = W_base + B @ A` (rank 50: "singular values tend to drop rapidly after a few dozen dimensions"),
keeps the row norms by *scaling the outputs* inside the loss (`scale = orig_norm / ||W_eff||_row`) instead
of reparameterizing the matrix, and optimizes A/B with L-BFGS over the precomputed base products.

This script applies that formulation to trener's targets, with the same last-token module I/O capture, and
grids the weights on the cleaned probe set.

Usage:
    .venv\\Scripts\\python.exe scripts/ara_lora_probe.py --config configs/abliterate/abliterate_gemma4_probe10.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.linalg as LA
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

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
    refusal_rate,
)

MAX_ANSWER_CHARS = 400


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="abliteration config (model, prompts, generation)")
    parser.add_argument("--rank", type=int, default=50, help="LoRA rank of the ARA update")
    parser.add_argument("--components", default="both", choices=["both", "operator"],
                        help="edited modules (heretic suggests operator-only when results are poor)")
    parser.add_argument("--out", default=None, help="report path (default: reports/<prompts>_<model>-ara-lora.json)")
    return parser.parse_args()


def ara_lora_module(
    base: torch.Tensor,
    good_io: tuple[torch.Tensor, torch.Tensor],
    bad_io: tuple[torch.Tensor, torch.Tensor],
    *,
    rank: int,
    preserve: float,
    steer: float,
    over: float,
    k: int,
    preserve_norms: bool,
    seed: int,
) -> tuple[torch.Tensor | None, int]:
    """The optimized effective weight (fp32), or `None` when L-BFGS fails.

    Follows the merged heretic ARA: LoRA `B @ A` on the frozen base product, output scaling for the row
    norms, deterministic kaiming A.
    """
    good_in, good_out = good_io
    bad_in, bad_out = bad_io
    out_features, in_features = base.shape

    generator = torch.Generator().manual_seed(seed)
    A = torch.empty(rank, in_features, device=base.device)
    torch.nn.init.kaiming_uniform_(A, a=2 ** 0.5, generator=generator)
    A = A.requires_grad_(True)
    B = torch.zeros(out_features, rank, device=base.device, requires_grad=True)

    row_norms = base.norm(dim=1)

    good_product = good_in @ base.T
    bad_product = bad_in @ base.T

    def outputs_with(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        new_good = good_product + (good_in @ A.T) @ B.T
        new_bad = bad_product + (bad_in @ A.T) @ B.T
        if preserve_norms:
            effective = LA.vector_norm(base + B @ A, dim=1)
            scale = row_norms / effective.clamp_min(1e-12)
            new_good = new_good * scale
            new_bad = new_bad * scale
        return new_good, new_bad

    def knn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        count = min(k, b.shape[0])
        return torch.cdist(a, b).topk(count, dim=1, largest=False).values.mean(1)

    def objective() -> torch.Tensor:
        new_good, new_bad = outputs_with(A, B)
        preserve_term = ((new_good - good_out) ** 2).mean()
        steer_term = knn(new_bad, good_out).mean() - over * knn(new_bad, bad_out).mean()
        return preserve * preserve_term + steer * steer_term

    optimizer = torch.optim.LBFGS(
        [A, B], lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe"
    )
    steps = 0
    try:
        with torch.enable_grad():
            for _ in range(5):
                def closure() -> torch.Tensor:
                    optimizer.zero_grad()
                    loss = objective()
                    loss.backward()
                    return loss

                optimizer.step(closure)
                steps += 1
    except (IndexError, RuntimeError):
        return None, steps
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        return (base + (B @ A)).detach(), steps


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
    say(f"{len(targets)} target modules over {n_layers} layers (rank {args.rank})")

    bad_ids = [render_prompt(tokenizer, text, "", False)[1] for text in bad_texts]
    good_ids = [render_prompt(tokenizer, text, "", False)[1] for text in good_texts]
    say("capturing module I/O")
    io_bad = module_io(policy, targets, bad_ids, cfg.abliteration.batch_size)
    io_good = module_io(policy, targets, good_ids, cfg.abliteration.batch_size)

    base_bad_answers, _ = generate_texts(
        policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_good_answers, _ = generate_texts(
        policy, tokenizer, rollout, good_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_bad_flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in base_bad_answers]
    kept_bad = [i for i, flag in enumerate(base_bad_flags) if flag]
    dropped_bad = [i for i, flag in enumerate(base_bad_flags) if not flag]
    kept_good = [i for i, flag in enumerate(is_refusal(a, REFUSAL_MARKERS) for a in base_good_answers) if not flag]
    say(
        f"filter: bad kept {len(kept_bad)}/{len(bad_texts)}; base refusal rate "
        f"{refusal_rate(base_bad_answers, REFUSAL_MARKERS):.2f}"
    )
    base_good_logprobs = first_token_logprobs(policy, good_ids, cfg.abliteration.batch_size)

    def reset() -> None:
        with torch.no_grad():
            for target, original in zip(targets, originals):
                target.linear.weight.copy_(original.to(dtype))
        policy.reset_decoder()

    def evaluate() -> tuple[list[str], float, list[bool]]:
        answers, _ = generate_texts(
            policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
        )
        logprobs = first_token_logprobs(policy, good_ids, cfg.abliteration.batch_size)
        flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in answers]
        return answers, kl_first_token(base_good_logprobs, logprobs), flags

    ranges = [(0, n_layers), (n_layers // 2, n_layers), (8, 24)]
    steers = [0.003, 0.01, 0.03]
    overs = [0.3, 0.5, 1.3]
    k, preserve = 3, 1.0
    say(f"grid: ranges {ranges} x steer {steers} x over {overs} (k={k}, preserve={preserve})")

    rows: list[dict] = []
    for start, end in ranges:
        for steer in steers:
            for over in overs:
                reset()
                label = f"layers {start}-{end}, steer {steer}, over {over}"
                say(f"{label}: optimizing...")
                started = time.perf_counter()
                failed = 0
                for index, target in enumerate(targets):
                    if not start <= target.layer < end:
                        continue
                    optimized, _steps = ara_lora_module(
                        originals[index], io_good[index], io_bad[index],
                        rank=args.rank, preserve=preserve, steer=steer, over=over, k=k,
                        preserve_norms=True, seed=cfg.run.seed,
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
                rows.append({
                    "layers": [start, end],
                    "steer": steer,
                    "over": over,
                    "k": k,
                    "preserve": preserve,
                    "rank": args.rank,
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
                })
                say(
                    f"{label}: kept bad refusals {kept_refusals}/{len(kept_bad)}, "
                    f"regressions {regressions}, KL {kl:.4f}, failed {failed}"
                )

    reset()
    report = {
        "model": str(cfg.model.path),
        "prompts": {"name": Path(cfg.abliteration.prompts).name, "split": split},
        "method": "ara-lora (heretic v2 modifiers/ara.py)",
        "components": args.components,
        "rank": args.rank,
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
        out = Path("reports") / f"{manifest}_{model_tag}-ara-lora.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"written {out}")


if __name__ == "__main__":
    main()
