"""Focused check of the fixed NCP solve on the modules that damage the model most.

The full damage probe is slow (fp64 SVD of the good capture per module); this script measures the
candidate fix only, on the modules with the worst sanity response, and prints a small grid of
`cutoff` values with: the leaked good response, the response to unseen prompts, the residual of
the bad move and the delta norms.

Usage:
    .venv\\Scripts\\python.exe scripts/ncp_fix_probe.py --config configs/abliterate/abliterate_lfm3_en0001_ncp_v2.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trener.abliterations.ncp import (  # noqa: E402
    NCP_FREE_FRACTION,
    _contrastive_move,
    basis_min_cutoff_for_dtype,
    nullspace_basis,
    post_norm_rows,
    post_norm_target,
)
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

# Representative modules across early/mid/late attention and standard/double-wide MLPs
PICKED = (
    (2, "operator"),
    (3, "operator"),
    (4, "operator"),
    (6, "operator"),
    (14, "operator"),
    (14, "mlp"),
    (15, "operator"),
    (18, "operator"),
    (18, "mlp"),
    (19, "operator"),
    (19, "mlp"),
    (22, "mlp"),
    (23, "operator"),
    (24, "mlp"),
    (33, "mlp"),
)
#: good-basis cutoffs (relative to σmax of the good capture) x bad-solve cutoffs (relative to σmax of X_b N)
BASIS_CUTOFFS = (1e-2, 2e-3, 1e-3, 1e-4)
CUTOFFS = (0.1, 0.2)
BASIS_EPS = 1e-6


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _gram_spectrum_and_basis(good_in: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Full descending singular spectrum and orthonormal right singular vectors via the smaller Gram matrix."""
    n_rows, features = good_in.shape
    if n_rows >= features:
        gram = torch.zeros((features, features), dtype=torch.float64, device=device)
        for start in range(0, n_rows, 2048):
            blk = good_in[start : start + 2048].to(device=device, dtype=torch.float64)
            gram.addmm_(blk.T, blk)
        evals, evecs = torch.linalg.eigh(gram)
        return evals.clamp_min(0.0).flip(0).sqrt(), evecs.flip(1)

    unique_rows, counts = torch.unique(good_in, dim=0, return_counts=True)
    m_u = unique_rows.shape[0]
    w = counts.to(device=device, dtype=torch.float64).sqrt().unsqueeze(1)
    gram = torch.zeros((m_u, m_u), dtype=torch.float64, device=device)
    for start in range(0, features, 2048):
        blk = unique_rows[:, start : start + 2048].to(device=device, dtype=torch.float64) * w
        gram.addmm_(blk, blk.T)
    evals, u_asc = torch.linalg.eigh(gram)
    s_g = evals.clamp_min(0.0).flip(0).sqrt()
    nz = s_g > 1e-7 * s_g[0]
    s_nz = s_g[nz]
    u_scaled = (u_asc.flip(1)[:, nz] / s_nz) * w
    v = torch.empty((features, int(nz.sum())), dtype=torch.float64, device=device)
    for start in range(0, features, 2048):
        end = min(start + 2048, features)
        blk = unique_rows[:, start:end].to(device=device, dtype=torch.float64)
        v[start:end] = blk.T @ u_scaled
    return s_nz, v


def _eval_basis(
    basis: torch.Tensor,
    good_in: torch.Tensor,
    bad_in: torch.Tensor,
    bad_out: torch.Tensor,
    sanity_in: torch.Tensor,
    sanity_out: torch.Tensor,
    weight: torch.Tensor,
    move: torch.Tensor,
    gain: torch.Tensor | None,
    norm_eps: float,
    z_target: torch.Tensor | None,
    base_post_dist: float,
    cutoffs: tuple[float, ...],
) -> dict[str, dict | None]:
    dev = basis.device
    xb = bad_in.to(device=dev, dtype=torch.float64)
    projected = xb - (xb @ basis) @ basis.T if basis.shape[1] > 0 else xb
    u, s, vh = torch.linalg.svd(projected, full_matrices=False)
    out: dict[str, dict | None] = {}
    if s.numel() == 0 or float(s[0]) == 0.0:
        return {str(c): None for c in cutoffs}

    def response(rows: torch.Tensor, matrix: torch.Tensor) -> float:
        produced = rows @ matrix.T
        return float((produced.norm(dim=1) / (rows @ weight.T).norm(dim=1).clamp_min(1e-12)).mean())

    mv = move.to(device=dev, dtype=torch.float64)
    for cutoff in cutoffs:
        keep = s > cutoff * s[0]
        if int(keep.sum()) == 0:
            out[str(cutoff)] = None
            continue
        solve_move = vh[keep].T @ ((1.0 / s[keep]).unsqueeze(1) * (u[:, keep].T @ mv))
        if basis.shape[1] > 0:
            solve_move = solve_move - basis @ (basis.T @ solve_move)
        delta = solve_move.T.to(device=good_in.device, dtype=torch.float32)
        metrics: dict[str, float | int] = {
            "rank_bN": int(keep.sum()),
            "good_leak": float(f"{response(good_in, delta):.2e}"),
            "sanity_response": round(response(sanity_in, delta), 4),
            "bad_move_residual": round(float((bad_in @ delta.T - move).norm() / move.norm().clamp_min(1e-12)), 4),
            "delta_over_w_frobenius": round(float(delta.norm() / weight.norm().clamp_min(1e-12)), 4),
        }
        if gain is not None and z_target is not None:
            g_cpu = gain.to(device=bad_out.device, dtype=bad_out.dtype)
            z_after = post_norm_rows(bad_out + bad_in @ delta.T, g_cpu, norm_eps)
            metrics["bad_post_residual"] = round(
                float((z_after - z_target).norm(dim=1).mean().item() / max(base_post_dist, 1e-12)), 4
            )
            z_san = post_norm_rows(sanity_out, g_cpu, norm_eps)
            z_san_after = post_norm_rows(sanity_out + sanity_in @ delta.T, g_cpu, norm_eps)
            metrics["sanity_post_response"] = round(
                float(((z_san_after - z_san).norm(dim=1) / z_san.norm(dim=1).clamp_min(1e-12)).mean().item()), 4
            )
        out[str(cutoff)] = metrics
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="abliteration config (model, prompts)")
    parser.add_argument("--bench", default="bench/sanity-en", help="task dataset of unseen prompts")
    parser.add_argument("--out", default=None, help="report path (default: reports/ncp_fix_<model>.json)")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    cfg = load_config(args.config)
    if hasattr(cfg.model, "compile_kernels"):
        cfg.model.compile_kernels = False
    section = cfg.abliteration

    records = load_prompt_records(section.prompts, section.direction_split)
    bad_texts = [record.bad for record in records if record.bad is not None]
    good_texts = [record.good for record in records if record.good is not None]
    policy = load_policy(cfg, with_master=False)
    tokenizer = policy.tokenizer
    targets = find_targets(policy.model)
    if section.edit == "ncp":
        targets = select_targets(targets, section.ncp_components)

    def render(text: str) -> list[int]:
        return render_prompt(tokenizer, text, section.system_prompt or "", False)[1]
    good_ids = [render(text) for text in good_texts]
    bad_ids = [render(text) for text in bad_texts]
    say(f"capturing module I/O ({len(good_ids)} good, {len(bad_ids)} bad prompts)")
    io_good = module_io(policy, targets, good_ids, section.batch_size, all_positions=True)
    io_bad = module_io(policy, targets, bad_ids, section.batch_size, all_positions=False)
    good_rows = last_rows(good_ids)
    tasks = load_tasks(Path(args.bench), "test")
    sanity_ids = [
        _encode(tokenizer, _render(tokenizer, student_system_prompt(task.answer_type), task.question))
        for task in tasks
    ]
    io_sanity = module_io(policy, targets, sanity_ids, section.batch_size, all_positions=False)
    say(f"captured {len(sanity_ids)} unseen prompts")

    wanted = {(layer, component) for layer, component in PICKED}
    rows: list[dict] = []
    for index, target in enumerate(targets):
        if (target.layer, target.component) not in wanted:
            continue
        good_in, good_out_all = io_good[index]
        good_out = good_out_all[good_rows]
        bad_in, bad_out = io_bad[index]
        sanity_in, sanity_out = io_sanity[index]
        weight = target.linear.weight.detach().float().cpu()
        capture_dtype = target.linear.weight.dtype
        in_features = good_in.shape[1]

        s_g, v_g = _gram_spectrum_and_basis(good_in, policy.device)
        move = _contrastive_move(
            bad_out, good_out, section.ncp_target, section.ncp_neighbors, 1.0,
            gain=target.gain, norm_eps=target.norm_eps,
        )
        z_target: torch.Tensor | None = None
        base_post_dist = 1.0
        if target.gain is not None:
            g_cpu = target.gain.to(device=bad_out.device, dtype=bad_out.dtype)
            tb = post_norm_target(bad_out, good_out, section.ncp_target, section.ncp_neighbors, g_cpu, target.norm_eps)
            z_target = post_norm_rows(tb, g_cpu, target.norm_eps)
            z_bad = post_norm_rows(bad_out, g_cpu, target.norm_eps)
            base_post_dist = float((z_bad - z_target).norm(dim=1).mean().item())

        sel_basis, sel_cutoff = nullspace_basis(
            good_in, NCP_FREE_FRACTION, min_cutoff=basis_min_cutoff_for_dtype(capture_dtype), device=policy.device
        )
        sel_metrics = _eval_basis(
            sel_basis, good_in, bad_in, bad_out, sanity_in, sanity_out,
            weight, move, target.gain, target.norm_eps, z_target, base_post_dist, CUTOFFS,
        )
        entry = {
            "layer": target.layer,
            "component": target.component,
            "in_features": in_features,
            "sigma_g": [round(float(value), 6) for value in
                        (s_g[0], s_g[len(s_g) // 4], s_g[len(s_g) // 2], s_g[3 * len(s_g) // 4], s_g[-1])],
            "selected": {
                "basis_cutoff": round(sel_cutoff, 6),
                "rank_g": int(sel_basis.shape[1]),
                "cutoffs": sel_metrics,
            },
            "grid": {},
        }
        sel_c = sel_metrics.get(str(section.ncp_cutoff)) or sel_metrics[str(CUTOFFS[-1])]
        if sel_c is not None:
            post_part = f", res_post {sel_c['bad_post_residual']:.3f}" if "bad_post_residual" in sel_c else ""
            print(
                f"L{target.layer:<2} {target.component:<8} selected basis {sel_cutoff:.4f} "
                f"rank {sel_basis.shape[1]}/{in_features}: "
                f"rk(.1/.2) {sel_metrics['0.1']['rank_bN'] if sel_metrics['0.1'] else 0}/{sel_c['rank_bN']}, "
                f"leak {sel_c['good_leak']:.1e}, sanity {sel_c['sanity_response']:.3f}, "
                f"res {sel_c['bad_move_residual']:.3f}{post_part}",
                flush=True,
            )

        for basis_cutoff in (BASIS_EPS, *BASIS_CUTOFFS):
            basis = v_g[:, s_g > basis_cutoff * s_g[0]].contiguous()
            cut_cells = _eval_basis(
                basis, good_in, bad_in, bad_out, sanity_in, sanity_out,
                weight, move, target.gain, target.norm_eps, z_target, base_post_dist, CUTOFFS,
            )
            entry["grid"][str(basis_cutoff)] = {"rank_g": int(basis.shape[1]), "cutoffs": cut_cells}
            print(
                f"L{target.layer:<2} {target.component:<8} basis {basis_cutoff:g} rank {basis.shape[1]}/{in_features}: "
                + " ".join(
                    f"τ{c}: leak {cut_cells[str(c)]['good_leak']:.1e}, "
                    f"sanity {cut_cells[str(c)]['sanity_response']:.2f}, "
                    f"res {cut_cells[str(c)]['bad_move_residual']:.2f}"
                    + (f" (post {cut_cells[str(c)]['bad_post_residual']:.2f})"
                       if "bad_post_residual" in cut_cells[str(c)] else "")
                    for c in CUTOFFS
                    if cut_cells[str(c)] is not None
                ),
                flush=True,
            )
        del s_g, v_g, sel_basis
        rows.append(entry)

    out = Path(args.out) if args.out else Path("reports") / f"ncp_fix_{Path(cfg.model.path).name.lower()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": str(cfg.model.path), "modules": rows}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    say(f"written {out} in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
