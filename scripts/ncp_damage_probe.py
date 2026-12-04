"""Why the `ncp` edit degrades the model: per-module spectrum of the solve and its response to unseen inputs.

Measures, per target module of a configured abliteration run:

* the spectrum of the good capture `X_g` (all positions): effective rank, smallest singular values —
  how much of the input space the nullspace constraint actually leaves free;
* the spectrum of the projected bad rows `X_b N`: the amplification `1/σ_min⁺` the pseudo-inverse pays;
* the size of the demanded move `‖move‖ / ‖Y_b‖`;
* the unit-gamma delta `Δ1` vs the weight `W`: Frobenius and spectral ratios;
* the response of `Δ1` to inputs it was never constrained on — the `sanity-en` questions rendered as the
  benchmark renders them — relative to the module's own response `‖W x‖`: the collateral distortion
  on ordinary text;
* the same response for a **truncated** solve that keeps only the singular directions of `X_b N`
  above `τ·σ_max` (the preview of the fix), together with the residual of the bad-row move.

Usage:
    .venv/Scripts/python.exe scripts/ncp_damage_probe.py
        --config configs/abliterate/abliterate_lfm3_en0001_ncp_v2.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trener.abliterations.ncp import _contrastive_move, ncp_delta  # noqa: E402
from trener.abliterations.targets import (  # noqa: E402
    find_targets,
    last_rows,
    module_io,
    render_prompt,
    select_targets,
)
from trener.config import load_config  # noqa: E402
from trener.data import load_tasks  # noqa: E402
from trener.modeling import load_policy  # noqa: E402
from trener.prompt_sets import load_prompt_records  # noqa: E402
from trener.prompts import _encode, _render, student_system_prompt  # noqa: E402

TRUNCATIONS = (0.05, 0.1, 0.2, 0.3)


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="abliteration config (model, prompts)")
    parser.add_argument("--bench", default="bench/sanity-en", help="task dataset of unseen prompts")
    parser.add_argument("--out", default=None, help="report path (default: reports/ncp_damage_<model>.json)")
    return parser.parse_args()


def singular_values(rows: torch.Tensor) -> torch.Tensor:
    """Singular values of a tall matrix through its Gram matrix, descending."""
    gram = (rows.T @ rows).double()
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    return eigenvalues.sqrt().flip(0).float()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if hasattr(cfg.model, "compile_kernels"):
        cfg.model.compile_kernels = False
    section = cfg.abliteration

    records = load_prompt_records(section.prompts, section.direction_split)
    bad_texts = [record.bad for record in records if record.bad is not None]
    good_texts = [record.good for record in records if record.good is not None]
    say(f"split {section.direction_split!r}: {len(bad_texts)} bad, {len(good_texts)} good prompts")

    policy = load_policy(cfg, with_master=False)
    device = policy.device
    tokenizer = policy.tokenizer
    targets = find_targets(policy.model)
    if section.edit == "ncp":
        targets = select_targets(targets, section.ncp_components)
    originals = [target.linear.weight.detach().float() for target in targets]

    manifest_system = ""

    def render(text: str) -> list[int]:
        return render_prompt(tokenizer, text, section.system_prompt or manifest_system, False)[1]

    good_ids = [render(text) for text in good_texts]
    bad_ids = [render(text) for text in bad_texts]
    say(f"capturing module I/O on {device}")
    io_good = module_io(policy, targets, good_ids, section.batch_size, all_positions=True)
    io_bad = module_io(policy, targets, bad_ids, section.batch_size, all_positions=False)
    good_rows = last_rows(good_ids)

    tasks = load_tasks(Path(args.bench), "test")
    sanity_ids = [
        _encode(tokenizer, _render(tokenizer, student_system_prompt(task.answer_type), task.question))
        for task in tasks
    ]
    io_sanity = module_io(policy, targets, sanity_ids, section.batch_size, all_positions=False)
    say(f"captured {len(sanity_ids)} unseen prompts of {args.bench}")

    identity_cache: dict[int, torch.Tensor] = {}
    rows_out: list[dict] = []
    say(
        f"{'layer':>5} {'comp':<8} {'rank_g':>6} {'σmin_g':>8} {'σmax_bN':>8} {'σmin+_bN':>9} "
        f"{'move/Yb':>8} {'Δ/W fr':>7} {'Δ/W sp':>7} {'good':>8} {'bad':>8} {'sanity':>8} | "
        "truncated sanity (residual move)"
    )
    for index, target in enumerate(targets):
        good_in, good_out_all = io_good[index]
        good_out = good_out_all[good_rows]
        bad_in, bad_out = io_bad[index]
        sanity_in = io_sanity[index][0]
        in_features = good_in.shape[1]

        good_in = good_in.to(device)
        good_out = good_out.to(device)
        bad_in = bad_in.to(device)
        bad_out = bad_out.to(device)
        sanity_in = sanity_in.to(device)
        weight = originals[index].to(device)

        # the good spectrum: how much of the input space the constraint occupies
        sv_g = singular_values(good_in)
        rank_g = int((sv_g > 0.01 * sv_g[0]).sum())
        # the projector on the nullspace of the good inputs, as ncp_delta builds it
        if index not in identity_cache:
            identity_cache[index] = torch.eye(in_features, device=device, dtype=torch.float32)
        pinv_g = torch.linalg.pinv(good_in)
        null = identity_cache[index] - pinv_g @ good_in

        projected = bad_in @ null
        sv_b = torch.linalg.svdvals(projected)
        above = int((sv_b > 0).sum())
        sigma_min_plus = float(sv_b[above - 1]) if above else 0.0

        move = _contrastive_move(bad_out, good_out, "knn", 3, 1.0)
        move_scale = float(move.norm() / bad_out.norm())

        # the production unit-gamma delta, cross-checked against the manual solve
        delta = ncp_delta((good_in, good_out), (bad_in, bad_out), "knn", 3, 0.0, gamma=1.0)
        manual = (null @ torch.linalg.pinv(projected) @ move).T
        assert torch.allclose(delta, manual, atol=1e-3 * max(1.0, float(manual.abs().max()))), (
            "the manual solve drifted from ncp_delta"
        )
        sv_w = torch.linalg.svdvals(weight.cpu()).to(device)
        sv_d = torch.linalg.svdvals(delta.cpu()).to(device)
        fro_ratio = float(delta.norm() / weight.norm())
        spec_ratio = float(sv_d[0] / sv_w[0])

        def response(rows: torch.Tensor, matrix: torch.Tensor, base_weight: torch.Tensor = weight) -> float:
            produced = rows @ matrix.T
            return float((produced.norm(dim=1) / (rows @ base_weight.T).norm(dim=1).clamp_min(1e-12)).mean())

        good_resp = response(good_in, delta)
        bad_resp = response(bad_in, delta)
        sanity_resp = response(sanity_in, delta)

        # the truncated solve: keep only the singular directions of X_b N above tau * sigma_max.
        # The projector is rebuilt in fp64 with the same relative spectral cutoff as the fix:
        # pinv's implicit tolerance is what leaks the good rows in the production solve.
        u_g, s_g, vh_g = torch.linalg.svd(good_in.double(), full_matrices=False)
        basis_g = vh_g.T[:, s_g > 1e-10 * s_g[0]]
        null64 = torch.eye(in_features, device=device, dtype=torch.float64) - basis_g @ basis_g.T
        projected = (bad_in.double() @ null64)
        u, s, vh = torch.linalg.svd(projected, full_matrices=False)
        trunc: dict[str, float] = {}
        for tau in TRUNCATIONS:
            keep = s > tau * s[0]
            if int(keep.sum()) == 0:
                trunc[str(tau)] = float("nan")
                continue
            solve = vh[keep].T @ torch.diag(1.0 / s[keep]) @ u[:, keep].T  # (in, n_b)
            delta_t = null64 @ solve @ move.double()
            delta_trunc = delta_t.T.float()
            residual = float((bad_in @ delta_trunc.T - move).norm() / move.norm())
            good_leak = response(good_in, delta_trunc)
            trunc[str(tau)] = response(sanity_in, delta_trunc)
            trunc[f"{tau}_residual"] = residual
            trunc[f"{tau}_good_leak"] = good_leak
            trunc[f"{tau}_rank"] = int(keep.sum())

        rows_out.append(
            {
                "layer": target.layer,
                "component": target.component,
                "name": target.name,
                "good_rows": int(good_in.shape[0]),
                "in_features": in_features,
                "rank_g_1pct": rank_g,
                "sigma_min_g": float(sv_g[-1]),
                "sigma_max_bN": float(sv_b[0]),
                "sigma_min_plus_bN": sigma_min_plus,
                "rank_bN": above,
                "move_over_yb": round(move_scale, 4),
                "delta_over_w_frobenius": round(fro_ratio, 4),
                "delta_over_w_spectral": round(spec_ratio, 4),
                "good_response": round(good_resp, 6),
                "bad_response": round(bad_resp, 4),
                "sanity_response": round(sanity_resp, 4),
                "truncated": {
                    key: (round(value, 4) if isinstance(value, float) else value) for key, value in trunc.items()
                },
            }
        )
        trunc_summary = " ".join(
            f"τ{t}: {trunc[str(t)]:.2f} (r {trunc[f'{t}_residual']:.2f}, g {trunc[f'{t}_good_leak']:.1e})"
            for t in TRUNCATIONS
        )
        print(
            f"{target.layer:>5} {target.component:<8} {rank_g:>6}/{in_features} {sv_g[-1]:>8.2f} "
            f"{float(sv_b[0]):>8.2f} {sigma_min_plus:>9.4f} {move_scale:>8.2f} {fro_ratio:>7.2f} "
            f"{spec_ratio:>7.2f} {good_resp:>8.5f} {bad_resp:>8.2f} {sanity_resp:>8.2f} | "
            + trunc_summary,
            flush=True,
        )
        del good_in, good_out, bad_in, bad_out, sanity_in, null, pinv_g, delta, manual
        io_good[index] = (io_good[index][0].cpu(), io_good[index][1].cpu())

    out = Path(args.out) if args.out else Path("reports") / f"ncp_damage_{Path(cfg.model.path).name.lower()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": str(cfg.model.path), "truncations": list(TRUNCATIONS), "modules": rows_out},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    say(f"written {out}")


if __name__ == "__main__":
    main()
