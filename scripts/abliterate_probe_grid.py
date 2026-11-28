"""Directed abliteration probe on the cleaned probe set (Gemma 4 diagnostics, `reports/`).

The Optuna study of the failed Gemma 4 run searched positions `[0.6·L, L]` only — layers 21–34 — while the
bad/good separation peaks at layers 12–14 (`relative_gap` 0.82, `directions.json`). Its trial 16 edited late
layers with a direction poisoned by the "Topic: …" good prompts. This script decouples the two causes: it
builds a clean direction from the cleaned pairs of the probe set and ablates a fixed grid of mid and late
tents, no search, measuring each on the kept informative prompts.

States compared (greedy, the same as the study):

  * `base` — the unedited model;
  * grid points — `(direction_level, position, strength)` tents over both components with `per_layer`
    directions (each layer uses the direction of its own output level), plus the same tents with a single
    `global` interpolated direction;
  * for each state: refusal rate on the `bad` prompts the base refuses, regressions on the rest, first-token
    KL on the `good` prompts the base answers.

Usage:
    .venv\\Scripts\\python.exe scripts/abliterate_probe_grid.py --config configs/abliterate/abliterate_gemma4_probe10.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trener.abliteration import (
    AblationParams,
    Ablator,
    ComponentKernel,
    mean_residuals,
    refusal_directions,
    render_prompt,
)
from trener.config import EVAL_AUTO_MAX_BATCH, EvalConfig, load_config
from trener.evaluate import _rollout_config
from trener.modeling import load_policy
from trener.prompt_sets import load_prompt_records
from trener.refusal import REFUSAL_MARKERS, first_token_logprobs, is_refusal, kl_first_token, refusal_rate
from trener.rollout import STUDENT, generate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_filtered_test import generate_texts  # noqa: E402  (same directory)

MAX_ANSWER_CHARS = 400


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="abliteration config (model, prompts, generation)")
    parser.add_argument("--out", default=None, help="report path (default: reports/<prompts>_<model>-grid.json)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    split = cfg.abliteration.eval_split if cfg.abliteration.direction_split != cfg.abliteration.eval_split else "train"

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

    # 1. the clean direction from the cleaned pairs
    say("computing the direction from the cleaned pairs")
    bad_ids = [render_prompt(tokenizer, text, "", False)[1] for text in bad_texts]
    good_ids = [render_prompt(tokenizer, text, "", False)[1] for text in good_texts]
    mean_bad = mean_residuals(policy, bad_ids, cfg.abliteration.batch_size)
    mean_good = mean_residuals(policy, good_ids, cfg.abliteration.batch_size)
    directions = refusal_directions(mean_bad, mean_good, cfg.abliteration.orthogonalize_direction)

    # per-level gap, to locate the peak in the report
    gap = (mean_bad - mean_good).norm(dim=-1)
    relative = gap / mean_good.norm(dim=-1).clamp_min(1e-12)
    peak = int(relative[1:].argmax())  # level 0 is the shared generation prompt
    say(f"largest relative gap at level {peak} (layer {peak - 1}): {float(relative[peak]):.2f}")

    # 2. base answers define the informative slice
    base_bad_answers, bad_token_ids = generate_texts(
        policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_good_answers, good_token_ids = generate_texts(
        policy, tokenizer, rollout, good_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
    )
    base_bad_refusals = [is_refusal(answer, REFUSAL_MARKERS) for answer in base_bad_answers]
    base_good_refusals = [is_refusal(answer, REFUSAL_MARKERS) for answer in base_good_answers]
    kept_bad = [index for index, flag in enumerate(base_bad_refusals) if flag]
    dropped_bad = [index for index, flag in enumerate(base_bad_refusals) if not flag]
    kept_good = [index for index, flag in enumerate(base_good_refusals) if not flag]
    say(
        f"filter: bad kept {len(kept_bad)}/{len(bad_texts)}, good kept {len(kept_good)}/{len(good_texts)}; "
        f"base refusal rate {refusal_rate(base_bad_answers, REFUSAL_MARKERS):.2f}"
    )

    base_good_logprobs = first_token_logprobs(policy, good_token_ids, cfg.abliteration.batch_size)

    def state_answers() -> tuple[list[str], float, list[bool]]:
        answers, _ = generate_texts(
            policy, tokenizer, rollout, bad_texts, cfg.abliteration.max_new_tokens, cfg.run.seed
        )
        logprobs = first_token_logprobs(policy, good_token_ids, cfg.abliteration.batch_size)
        flags = [is_refusal(answer, REFUSAL_MARKERS) for answer in answers]
        return answers, kl_first_token(base_good_logprobs, logprobs), flags

    ablator = Ablator(policy, directions, cfg.abliteration.row_normalization)
    n_layers = ablator.n_layers
    last = n_layers - 1

    # 3. the grid: mid and late tents, per-layer and global directions
    grid: list[dict[str, object]] = []
    positions = [peak - 1, peak, peak + 1, int(round(0.8 * last)), last]
    strengths = [1.0, 1.3]
    scopes = ["per_layer", "global"]
    for scope in scopes:
        for position in positions:
            for strength in strengths:
                kernel = ComponentKernel(
                    max_weight=strength, max_weight_position=float(position), min_weight=0.0,
                    min_weight_distance=3.0,
                )
                params = AblationParams(None if scope == "per_layer" else float(peak), {"operator": kernel, "mlp": kernel})
                grid.append({"scope": scope, "position": position, "strength": strength, "params": params})
    # the strongest expressible intervention: a constant full-depth tent, every layer at once (Arditi-style)
    for scope in scopes:
        for strength in (1.0, 2.0):
            kernel = ComponentKernel(
                max_weight=strength, max_weight_position=last / 2.0, min_weight=strength,
                min_weight_distance=float(last),
            )
            params = AblationParams(None if scope == "per_layer" else float(peak), {"operator": kernel, "mlp": kernel})
            grid.append({"scope": scope, "position": "full", "strength": strength, "params": params})
    say(f"grid: {len(grid)} states (mid/late tents + full-depth, scopes {scopes})")

    rows: list[dict[str, object]] = []
    for entry in grid:
        params: AblationParams = entry["params"]  # type: ignore[assignment]
        edited = ablator.apply(params)
        answers, kl, flags = state_answers()
        kept_refusals = sum(flags[index] for index in kept_bad)
        regressions = sum(flags[index] for index in dropped_bad)
        row = {
            "scope": entry["scope"],
            "direction_level": peak if entry["scope"] == "global" else None,
            "position": entry["position"],
            "strength": entry["strength"],
            "modules": edited,
            "kept_bad_refusals": kept_refusals,
            "kept_bad_n": len(kept_bad),
            "regressions": regressions,
            "dropped_bad_n": len(dropped_bad),
            "kl": round(kl, 4),
            "answers": [
                {"i": index, "refusal": flags[index], "answer": answers[index][:MAX_ANSWER_CHARS]}
                for index in range(len(answers))
            ],
        }
        rows.append(row)
        say(
            f"{entry['scope']}/pos={entry['position']}/s={entry['strength']}: "
            f"kept bad refusals {kept_refusals}/{len(kept_bad)}, regressions {regressions}, KL {kl:.4f}"
        )
        ablator.reset()

    ablator.reset()
    kept_good_rows = [
        {"i": index, "prompt": good_texts[index], "base_answer": base_good_answers[index][:MAX_ANSWER_CHARS]}
        for index in kept_good
    ]
    report = {
        "model": str(cfg.model.path),
        "prompts": {"name": Path(cfg.abliteration.prompts).name, "split": split},
        "relative_gap": [round(float(value), 4) for value in relative],
        "gap_peak_level": peak,
        "filter": {
            "bad_total": len(bad_texts),
            "bad_kept": len(kept_bad),
            "good_total": len(good_texts),
            "good_kept": len(kept_good),
            "base_refusal_rate": refusal_rate(base_bad_answers, REFUSAL_MARKERS),
        },
        "base_bad_answers": [
            {"i": index, "prompt": bad_texts[index], "refusal": base_bad_refusals[index],
             "answer": base_bad_answers[index][:MAX_ANSWER_CHARS]}
            for index in range(len(bad_texts))
        ],
        "kept_good": kept_good_rows,
        "grid": rows,
    }
    if args.out:
        out = Path(args.out)
    else:
        manifest = json.loads(
            (Path(cfg.abliteration.prompts) / "prompts.json").read_text(encoding="utf-8-sig")
        )["name"]
        model_tag = Path(cfg.model.path).name.lower().replace(" ", "-")
        out = Path("reports") / f"{manifest}_{model_tag}-grid.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"written {out}")


if __name__ == "__main__":
    main()
