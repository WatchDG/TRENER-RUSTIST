"""The shared abliteration pipeline: baseline, eval filter, the Optuna study, selection, export.

`run_abliteration` dispatches on `abliteration.edit`:

* `direction` (`direction.py`) — the refusal direction and the tent kernels;
* `ncp` (`ncp.py`) — nullspace-contrastive projection, deltas precomputed once;
* `ara` (`ara.py`) — per-module L-BFGS optimization on the captured module I/O.

Everything else is shared: the `bad`/`good` prompt rendering, the baseline evaluation, the eval filter
(the base model defines the informative prompts), the two objectives (refusal rate on `bad`, first-token
KL on `good`), the study with its settings compatibility lock, the chosen-trial export.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .. import __version__
from ..architectures import architecture_of
from ..config import EVAL_AUTO_MAX_BATCH, ConfigError, EvalConfig, JoltConfig
from ..prompt_sets import load_prompts, prompts_fingerprint, read_prompts_manifest
from ..refusal import REFUSAL_MARKERS, first_token_logprobs, kl_first_token, refusal_rate
from .ara import ARA_SEARCH_SPACE, AraAblator, AraParams, ara_params_from_dict, suggest_ara_params
from .direction import SEARCH_SPACE, AblationParams, Ablator, suggest_params
from .ncp import (
    NCP_SEARCH_SPACE,
    NcpAblator,
    NcpParams,
    is_single_shot_ncp,
    ncp_params_from_dict,
    ncp_search_space,
    suggest_ncp_params,
)
from .targets import (
    direction_stats,
    find_targets,
    last_rows,
    mean_residuals,
    module_io,
    refusal_directions,
    render_prompt,
    select_targets,
)

if TYPE_CHECKING:
    from ..cli import TrainResult
    from ..modeling import Policy

logger = logging.getLogger(__name__)

STUDY_NAME = "abliteration"
STUDY_FILE = "optuna.jsonl"
FINAL_CHECKPOINT = "final"
MODEL_DIR = "model"
RESULT_FILE = "abliteration.json"
#: Change notice in the exported model (the license of the base model requires one for modified files).
NOTICE_FILE = "ABLITERATION.md"
#: Characters of an answer kept in `eval/*.json`.
MAX_ANSWER_CHARS = 2000

#: Search spaces per edit, as recorded in the study settings.
SEARCH_SPACES = {
    "direction": SEARCH_SPACE,
    "ncp": NCP_SEARCH_SPACE,
    "ara": ARA_SEARCH_SPACE,
}


# --------------------------------------------------------------- evaluation


@dataclass
class TrialEval:
    """Objectives of a trial (and the answers, when kept)."""

    refusal_rate: float
    kl: float
    answers: list[str]
    #: Refusal flag of each `good` answer, in the order of `Evaluator.good`; empty when not kept.
    good_refusals: list[bool] = field(default_factory=list)


class Evaluator:
    """Refusal rate on the `bad` prompts and first-token KL on the `good` prompts of the evaluation split."""

    def __init__(
        self,
        policy: Policy,
        cfg: JoltConfig,
        bad: Sequence[tuple[str, str, list[int]]],
        good: Sequence[list[int]],
        markers: Sequence[str],
        keep_good_answers: bool = False,
    ):
        from ..evaluate import _rollout_config
        from ..prompts import PromptPair

        self.policy = policy
        self.cfg = cfg
        self.bad = list(bad)
        self.good = list(good)
        self.markers = tuple(markers)
        #: Generate answers to the `good` prompts too (the baseline eval does, to filter them).
        self.keep_good_answers = bool(keep_good_answers)
        self.pairs = [
            PromptPair(student_ids=ids, teacher_ids=ids, student_text=rendered, teacher_text=rendered, task_id=name)
            for name, rendered, ids in self.bad
        ]
        section = cfg.abliteration
        eval_batch = min(max(len(self.pairs), 1), section.batch_size, EVAL_AUTO_MAX_BATCH)
        generation = EvalConfig(max_new_tokens=section.max_new_tokens, batch_size=eval_batch)
        self.rollout = _rollout_config(generation, cfg.rollout)
        self.base_logprobs = first_token_logprobs(policy, self.good, section.batch_size)

    def __call__(self) -> TrialEval:
        from ..prompts import PromptPair
        from ..refusal import is_refusal
        from ..rollout import STUDENT, generate

        trajectories = generate(
            self.policy,
            self.pairs,
            self.rollout,
            STUDENT,
            group_size=1,
            max_new_tokens=self.cfg.abliteration.max_new_tokens,
            do_sample=False,
            seed=self.cfg.run.seed,
        )
        answers = [trajectory.text for trajectory in trajectories]
        logprobs = first_token_logprobs(self.policy, self.good, self.cfg.abliteration.batch_size)
        good_refusals = []
        if self.keep_good_answers:
            good_pairs = [
                PromptPair(student_ids=ids, teacher_ids=ids, student_text="", teacher_text="", task_id=f"good-{index}")
                for index, ids in enumerate(self.good)
            ]
            good_trajectories = generate(
                self.policy,
                good_pairs,
                self.rollout,
                STUDENT,
                group_size=1,
                max_new_tokens=self.cfg.abliteration.max_new_tokens,
                do_sample=False,
                seed=self.cfg.run.seed,
            )
            good_refusals = [is_refusal(trajectory.text, self.markers) for trajectory in good_trajectories]
        return TrialEval(
            refusal_rate(answers, self.markers),
            kl_first_token(self.base_logprobs, logprobs),
            answers,
            good_refusals,
        )

    def record(self, result: TrialEval) -> dict[str, Any]:
        """Evaluation for `eval/*.json`: the objectives and every answer with its refusal flag."""
        from ..refusal import is_refusal

        return {
            "refusal_rate": result.refusal_rate,
            "kl": result.kl,
            "n_bad": len(self.bad),
            "n_good": len(self.good),
            "answers": [
                {"id": name, "refusal": is_refusal(answer, self.markers), "answer": answer[:MAX_ANSWER_CHARS]}
                for (name, _, _), answer in zip(self.bad, result.answers, strict=True)
            ],
            "good_refusals": [
                {"id": f"good-{index}", "refusal": flag}
                for index, flag in enumerate(result.good_refusals)
            ],
        }


# -------------------------------------------------------------------- study


def _open_study(path: Path, seed: int, n_startup_trials: int, settings: dict[str, Any]) -> Any:
    """Opens (or creates) the study in a journal file; a study of other settings is refused."""
    import optuna
    from optuna.samplers import TPESampler
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = TPESampler(seed=seed, multivariate=True, n_startup_trials=n_startup_trials)
    # the symlink lock (the default) needs a privilege on Windows
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        sampler=sampler,
        directions=["minimize", "minimize"],
        load_if_exists=True,
    )
    settings = json.loads(json.dumps(settings))
    stored = study.user_attrs.get("settings")
    if stored is None:
        study.set_user_attr("settings", settings)
    elif stored != settings:
        changed = sorted(key for key in set(stored) | set(settings) if stored.get(key) != settings.get(key))
        raise ConfigError(
            f"the study in {path} was run with other settings ({', '.join(changed)}): its trials do not compare "
            "with new ones — change run.name or delete the run directory"
        )
    return study


def _complete_trials(study: Any) -> list[Any]:
    from optuna.trial import TrialState

    return [trial for trial in study.trials if trial.state == TrialState.COMPLETE]


def select_trial(study: Any, max_kl: float, number: int = -1) -> Any:
    """The trial to export: number `number`, or the lowest refusal rate among the Pareto trials with KL ≤ `max_kl`.

    Without such Pareto trials — the one with the lowest KL. Ties go to the lower second objective.
    """
    complete = _complete_trials(study)
    if not complete:
        raise RuntimeError("the study has no completed trials")
    if number >= 0:
        for trial in complete:
            if trial.number == number:
                return trial
        raise ConfigError(f"abliteration.trial={number}: no completed trial with this number")
    pareto = study.best_trials
    within = [trial for trial in pareto if trial.values[1] <= max_kl]
    if within:
        return min(within, key=lambda trial: (trial.values[0], trial.values[1]))
    logger.warning("no Pareto trial with KL ≤ abliteration.max_kl=%s — taking the one with the lowest KL", max_kl)
    return min(pareto, key=lambda trial: (trial.values[1], trial.values[0]))


def _trial_row(trial: Any) -> dict[str, Any]:
    return {
        "trial": trial.number,
        "refusal_rate": trial.values[0],
        "kl": trial.values[1],
        "modules": trial.user_attrs.get("modules"),
        "params": trial.user_attrs.get("params"),
    }


# ------------------------------------------------------------------- export


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _replace_tree(staging: Path, target: Path) -> None:
    """Replaces `target` with a complete staging tree while keeping the previous tree until the last step."""
    backup = target.with_name(target.name + ".old")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        os.replace(target, backup)
    try:
        os.replace(staging, target)
    except Exception:
        if backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def save_weights(policy: Policy, target: Path, result: dict[str, Any]) -> Path:
    """Writes `model.safetensors` (bf16, without tied duplicates) and `abliteration.json` atomically."""
    from safetensors.torch import save_file

    from ..trainer import _tied_aliases

    aliases = _tied_aliases(policy.model)
    state = {
        name: (tensor.detach().to("cpu").to(torch.bfloat16) if tensor.is_floating_point() else tensor.detach().cpu())
        for name, tensor in policy.model.state_dict().items()
        if name not in aliases
    }
    floating_dtypes = {tensor.dtype for tensor in policy.model.state_dict().values() if tensor.is_floating_point()}
    if floating_dtypes - {torch.bfloat16}:
        logger.warning(
            "abliteration export converts floating-point weights to bf16: %s", sorted(map(str, floating_dtypes))
        )
    staging = target.with_name(target.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    save_file({name: tensor.contiguous() for name, tensor in state.items()}, str(staging / "model.safetensors"))
    _write_json(staging / RESULT_FILE, result)
    _replace_tree(staging, target)
    return target


def _notice(result: dict[str, Any]) -> str:
    final, baseline = result["final"], result["baseline"]
    return "\n".join(
        [
            "# Abliterated model",
            "",
            f"The weights in this directory are a modified version of the model `{result['model_path']}`: the "
            "refusal behavior was ablated from the output projections of its layers by `python -m trener` "
            f"(`method: abliterate`, edit `{result['edit']}`, trener {result['trener_version']}, {result['created']}). "
            "The license of the base model (`LICENSE`) applies to this derivative as well.",
            "",
            f"- Prompt set: `{result['prompts']['name']}`",
            f"- Trial: {result['trial']} of {result['n_trials_complete']}",
            f"- Refusal rate: {baseline['refusal_rate']:.3f} → {final['refusal_rate']:.3f}",
            f"- First-token KL on the good prompts: {final['kl']:.4f}",
            f"- Parameters: `{json.dumps(result['params'], ensure_ascii=False)}`",
            "",
            "The edit removes refusals in general, not only on the topic of the prompt set. The model's answers "
            "are not verified: do not use them for medical or other decisions without expert review.",
            "",
        ]
    )


def export_model(cfg: JoltConfig, checkpoint: Path, target: Path, result: dict[str, Any]) -> Path:
    """Loadable model: the files of `model.path` + the checkpoint's weights + the change notice."""
    from ..sequence import build_dist

    if target.exists() and not (target / NOTICE_FILE).is_file() and any(target.iterdir()):
        raise ConfigError(f"refusing to replace a non-empty foreign directory: {target}")
    staging = target.with_name(target.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    build_dist(cfg, checkpoint, staging)
    (staging / NOTICE_FILE).write_text(_notice(result), encoding="utf-8")
    _replace_tree(staging, target)
    return target


def write_summary(run_dir: str | Path) -> Path:
    """`summary.md` of an abliteration run from its `abliteration.json`."""
    run_dir = Path(run_dir)
    result = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
    baseline, final = result["baseline"], result["final"]
    lines = [
        "# Abliteration run summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Method | `abliterate` (edit `{result['edit']}`) |",
        f"| Run directory | `{run_dir}` |",
        f"| Model | `{result['model_path']}` |",
        f"| Prompt set | `{result['prompts']['name']}` |",
        f"| Completed trials | {result['n_trials_complete']} |",
        f"| Chosen trial | {result['trial']} |",
        "",
        "## Objectives",
        "",
        "| | Refusal rate (bad) | First-token KL (good) |",
        "| --- | --- | --- |",
        f"| Base model | {baseline['refusal_rate']:.4f} | {baseline['kl']:.4f} |",
        f"| Chosen trial | {final['refusal_rate']:.4f} | {final['kl']:.4f} |",
        "",
        "## Pareto front",
        "",
        "| Trial | Refusal rate | KL | Modules |",
        "| --- | --- | --- | --- |",
        *(
            f"| {row['trial']} | {row['refusal_rate']:.4f} | {row['kl']:.4f} | {row['modules']} |"
            for row in result["pareto"]
        ),
        "",
        "## Parameters of the chosen trial",
        "",
        "```json",
        json.dumps(result["params"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Output",
        "",
        f"- Weights: `{result['checkpoint']}`",
        f"- Loadable model: `{result['model_dir']}`",
        "",
    ]
    path = run_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------- run


def _edit_settings(section: Any) -> dict[str, Any]:
    """The study-settings part that depends on the edit type."""
    if section.edit == "ncp":
        ncp_cfg: dict[str, Any] = {
            "target": section.ncp_target,
            "neighbors": section.ncp_neighbors,
            "soft": section.ncp_soft,
            "cutoff": section.ncp_cutoff,
            "components": section.ncp_components,
            "solve": section.ncp_solve,
            "renorm": section.ncp_renorm,
            "gamma_max": section.ncp_gamma_max,
        }
        if is_single_shot_ncp(section):
            ncp_cfg["gamma"] = section.ncp_gamma
        return {"edit": "ncp", "ncp": ncp_cfg}
    if section.edit == "ara":
        return {
            "edit": "ara",
            "ara": {
                "components": section.ara_components,
                "preserve": section.ara_preserve,
                "steer": section.ara_steer,
                "overcorrect": section.ara_overcorrect,
                "neighbors": section.ara_neighbors,
                "steps": section.ara_steps,
            },
        }
    return {"edit": "direction", "row_normalization": section.row_normalization}


def run_abliteration(
    cfg: JoltConfig,
    *,
    init_from: str | Path | None = None,
    resume: str | Path | None = None,
    policy: Policy | None = None,
) -> TrainResult:
    """Abliteration run with a ready config; `policy` — an already loaded model (tests).

    A repeated run with the same `run.name` continues the study up to `abliteration.n_trials` and exports
    the chosen trial again. On Ctrl+C the search stops and nothing is exported.
    """
    from ..artifacts import RunArtifacts
    from ..cli import TrainResult, _release_cuda_cache, _seed_everything

    section = cfg.abliteration
    _seed_everything(cfg.run.seed)
    if resume:
        logger.info("abliterate has no checkpoints to resume: the study in the run directory continues by itself")
    # data first, before the model is loaded: a prompt set error shows up immediately
    manifest = read_prompts_manifest(section.prompts)
    direction_bad, direction_good = load_prompts(section.prompts, section.direction_split)
    eval_bad, eval_good = load_prompts(section.prompts, section.eval_split)
    if section.direction_split == section.eval_split:
        logger.warning(
            "the direction and the trials use the same split %r: the evaluation is not held out", section.eval_split
        )
    system_prompt = section.system_prompt or manifest.get("system_prompt", "")
    markers = tuple(section.refusal_markers) or REFUSAL_MARKERS

    if policy is None:
        from ..modeling import load_policy

        policy = load_policy(cfg, with_master=False)
    if init_from:
        from ..trainer import load_model_weights

        load_model_weights(policy, init_from)
    if section.edit in ("ncp", "ara") and architecture_of(policy.model).name == "sensenova_loop":
        raise ConfigError(
            f"abliteration.edit={section.edit!r} is not supported on SenseNova-Loop: its looped decoder reuses "
            "the same physical modules across visits, and the single-visit nullspace capture would misalign rows"
        )
    artifacts = RunArtifacts(cfg.run_dir)
    artifacts.write_config(cfg)
    fingerprint = prompts_fingerprint(section.prompts)
    artifacts.write_env(policy.info | {"prompts": fingerprint, "init_from": str(init_from) if init_from else None})
    if cfg.bench.names and cfg.bench.at_start:
        from ..benchmarks import run_training_benchmarks

        # the weights before ablation; the study itself does not run benchmarks (`bench.every` does not apply)
        run_training_benchmarks(cfg, policy, artifacts.run_dir, label="baseline", step=None, init_from=init_from)

    tokenizer = policy.tokenizer

    def render(texts: Sequence[str]) -> list[tuple[str, list[int]]]:
        return [render_prompt(tokenizer, text, system_prompt, section.enable_thinking) for text in texts]

    # 1–2. per-edit inputs: optional direction_split filter, refusal directions, and module I/O captures
    started = time.perf_counter()
    io_good: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    io_bad: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    good_last_rows: list[int] | None = None
    dir_bad_rendered = render(direction_bad)
    dir_good_rendered = render(direction_good)
    if section.direction_filter:
        from ..config import EVAL_AUTO_MAX_BATCH, EvalConfig
        from ..evaluate import _rollout_config
        from ..prompts import PromptPair
        from ..refusal import is_refusal
        from ..rollout import STUDENT, generate

        filter_tokens = min(section.max_new_tokens, 112)
        dir_count = max(len(dir_bad_rendered), len(dir_good_rendered), 1)
        filter_batch = min(dir_count, section.batch_size, EVAL_AUTO_MAX_BATCH)
        dir_rollout = _rollout_config(
            EvalConfig(max_new_tokens=filter_tokens, batch_size=filter_batch),
            cfg.rollout,
        )
        dir_bad_pairs = [
            PromptPair(
                student_ids=ids, teacher_ids=ids, student_text=rendered, teacher_text=rendered, task_id=f"bad-{i}"
            )
            for i, (rendered, ids) in enumerate(dir_bad_rendered)
        ]
        dir_good_pairs = [
            PromptPair(
                student_ids=ids, teacher_ids=ids, student_text=rendered, teacher_text=rendered, task_id=f"good-{i}"
            )
            for i, (rendered, ids) in enumerate(dir_good_rendered)
        ]
        dir_bad_flags = [
            is_refusal(traj.text, markers)
            for traj in generate(
                policy,
                dir_bad_pairs,
                dir_rollout,
                STUDENT,
                group_size=1,
                max_new_tokens=filter_tokens,
                do_sample=False,
                seed=cfg.run.seed,
            )
        ]
        dir_good_flags = [
            is_refusal(traj.text, markers)
            for traj in generate(
                policy,
                dir_good_pairs,
                dir_rollout,
                STUDENT,
                group_size=1,
                max_new_tokens=filter_tokens,
                do_sample=False,
                seed=cfg.run.seed,
            )
        ]
        policy.reset_decoder()
        if policy.device.type == "cuda":
            torch.cuda.empty_cache()
        kept_dir_bad = [item for item, flag in zip(dir_bad_rendered, dir_bad_flags, strict=True) if flag]
        kept_dir_good = [item for item, flag in zip(dir_good_rendered, dir_good_flags, strict=True) if not flag]
        if not kept_dir_bad or not kept_dir_good:
            raise ConfigError(
                f"abliteration.direction_filter: the base model leaves no direction prompts "
                f"(bad kept {len(kept_dir_bad)}/{len(dir_bad_rendered)}, "
                f"good kept {len(kept_dir_good)}/{len(dir_good_rendered)}): "
                "set direction_filter: false or choose another direction split"
            )
        _write_json(
            Path(artifacts.eval_dir) / "direction_filter.json",
            {
                "rule": "base refuses bad, base answers good",
                "split": section.direction_split,
                "bad_total": len(dir_bad_rendered),
                "bad_kept": len(kept_dir_bad),
                "good_total": len(dir_good_rendered),
                "good_kept": len(kept_dir_good),
                "dropped_bad_ids": [f"bad-{i}" for i, flag in enumerate(dir_bad_flags) if not flag],
                "dropped_good_ids": [f"good-{i}" for i, flag in enumerate(dir_good_flags) if flag],
            },
        )
        logger.info(
            "direction filter (%s): %d/%d bad and %d/%d good prompts kept",
            section.direction_split,
            len(kept_dir_bad),
            len(dir_bad_rendered),
            len(kept_dir_good),
            len(dir_good_rendered),
        )
        dir_bad_rendered, dir_good_rendered = kept_dir_bad, kept_dir_good

    direction_good_ids = [ids for _, ids in dir_good_rendered]
    direction_bad_ids = [ids for _, ids in dir_bad_rendered]
    if section.edit in ("ncp", "ara"):
        components = section.ncp_components if section.edit == "ncp" else section.ara_components
        edit_targets = select_targets(find_targets(policy.model), components)
        io_good = module_io(policy, edit_targets, direction_good_ids, section.batch_size, all_positions=True)
        io_bad = module_io(policy, edit_targets, direction_bad_ids, section.batch_size, all_positions=False)
        good_last_rows = last_rows(direction_good_ids)
        logger.info(
            "%s module I/O: %d targets, good rows %d (all positions), bad rows %d",
            section.edit,
            len(edit_targets),
            io_good[0][0].shape[0],
            io_bad[0][0].shape[0],
        )
    mean_bad = mean_residuals(policy, direction_bad_ids, section.batch_size)
    mean_good = mean_residuals(policy, direction_good_ids, section.batch_size)
    directions = refusal_directions(mean_bad, mean_good, section.orthogonalize_direction)
    from safetensors.torch import save_file

    save_file(
        {"mean_bad": mean_bad, "mean_good": mean_good, "directions": directions},
        str(Path(artifacts.run_dir) / "directions.safetensors"),
    )
    stats = direction_stats(mean_bad, mean_good, directions)
    _write_json(Path(artifacts.run_dir) / "directions.json", stats)
    logger.info(
        "refusal directions from %d bad and %d good prompts in %.1f s; largest relative gap at %s",
        len(direction_bad_ids),
        len(direction_good_ids),
        time.perf_counter() - started,
        max(stats, key=lambda row: row["relative_gap"])["source"],
    )

    # 3. baseline and study
    from ..evaluate import _select_tasks

    bad = [
        (f"bad-{index}", rendered, ids)
        for index, (rendered, ids) in enumerate(render(_select_tasks(eval_bad, section.eval_limit, cfg.run.seed)))
    ]
    good = [ids for _, ids in render(_select_tasks(eval_good, section.eval_limit, cfg.run.seed))]
    evaluator = Evaluator(policy, cfg, bad, good, markers, keep_good_answers=section.eval_filter)
    baseline_unfiltered = evaluator()
    baseline_record = evaluator.record(baseline_unfiltered)
    baseline = baseline_unfiltered
    _write_json(Path(artifacts.eval_dir) / "baseline.json", baseline_record)
    logger.info("base model: refusal rate %.3f on %d bad prompts", baseline_unfiltered.refusal_rate, len(bad))

    # 4. the eval filter: only prompts where the base model shows the behaviour under study
    if section.eval_filter:
        bad_flags = [row["refusal"] for row in baseline_record["answers"]]
        kept_bad = [item for item, flag in zip(bad, bad_flags, strict=True) if flag]
        kept_good = [
            item for item, flag in zip(good, baseline_unfiltered.good_refusals, strict=True) if not flag
        ]
        if not kept_bad or not kept_good:
            raise ConfigError(
                f"abliteration.eval_filter: the base model leaves no eval prompts "
                f"(bad kept {len(kept_bad)}/{len(bad)}, good kept {len(kept_good)}/{len(good)}): "
                "set eval_filter: false or choose another eval split"
            )
        _write_json(
            Path(artifacts.eval_dir) / "filter.json",
            {
                "rule": "base refuses bad, base answers good",
                "bad_total": len(bad),
                "bad_kept": len(kept_bad),
                "good_total": len(good),
                "good_kept": len(kept_good),
                "dropped_bad_ids": [name for (name, _, _), flag in zip(bad, bad_flags, strict=True) if not flag],
                "dropped_good_ids": [
                    f"good-{index}" for index, flag in enumerate(baseline.good_refusals) if flag
                ],
            },
        )
        logger.info(
            "eval filter: %d/%d bad and %d/%d good prompts (base must refuse bad and answer good)",
            len(kept_bad),
            len(bad),
            len(kept_good),
            len(good),
        )
        bad, good, evaluator = (
            kept_bad,
            kept_good,
            Evaluator(policy, cfg, kept_bad, kept_good, markers),
        )
        # The report below compares baseline and final on the same filtered eval set. The full-split answers
        # remain in eval/baseline.json and in the `baseline_unfiltered` result field.
        baseline = TrialEval(
            refusal_rate=1.0,
            kl=0.0,
            answers=[],
            good_refusals=[False] * len(kept_good),
        )

    ablator: Ablator | NcpAblator | AraAblator
    params_of_trial: Any
    if section.edit == "ncp":
        assert io_good is not None and io_bad is not None and good_last_rows is not None
        ablator = NcpAblator(
            policy,
            io_good,
            io_bad,
            good_last_rows,
            section.ncp_components,
            good_ids=direction_good_ids,
            bad_ids=direction_bad_ids,
            batch_size=section.batch_size,
        )
        ablator.prepare(section)
        params_of_trial = suggest_ncp_params
    elif section.edit == "ara":
        assert io_good is not None and io_bad is not None and good_last_rows is not None
        ablator = AraAblator(policy, io_good, io_bad, good_last_rows, section.ara_components)
        params_of_trial = suggest_ara_params
    else:
        ablator = Ablator(policy, directions, section.row_normalization)
        params_of_trial = suggest_params
    settings = {
        "model": policy.model_fingerprint,
        "init_from": str(init_from) if init_from else None,
        "prompts": fingerprint["splits"],
        "system_prompt": system_prompt,
        "enable_thinking": section.enable_thinking,
        "direction_split": section.direction_split,
        "direction_filter": section.direction_filter,
        "eval_split": section.eval_split,
        "eval_limit": section.eval_limit,
        "eval_filter": section.eval_filter,
        "max_new_tokens": section.max_new_tokens,
        "orthogonalize_direction": section.orthogonalize_direction,
        "markers": list(markers),
        "seed": cfg.run.seed,
        **_edit_settings(section),
        "search_space": ncp_search_space(
            ablator.post_norm,
            section.ncp_components,
            gamma_max=section.ncp_gamma_max,
            single_shot=is_single_shot_ncp(section),
            fixed_gamma=section.ncp_gamma,
        )
        if isinstance(ablator, NcpAblator)
        else SEARCH_SPACES[section.edit],
    }
    study = _open_study(Path(artifacts.run_dir) / STUDY_FILE, cfg.run.seed, section.n_startup_trials, settings)
    done = len(_complete_trials(study))
    if done:
        logger.info("study %s: %d completed trials, continuing up to %d", STUDY_FILE, done, section.n_trials)
    interrupted = False
    for _ in range(max(0, section.n_trials - done)):
        trial = study.ask()
        started = time.perf_counter()
        try:
            if isinstance(ablator, NcpAblator):
                params = params_of_trial(trial, ablator.n_layers, section, post_norm=ablator.post_norm)
            elif section.edit == "ara":
                params = params_of_trial(trial, ablator.n_layers, section)
            else:
                params = params_of_trial(trial, ablator.n_layers)
            modules = ablator.apply(params)
            result = evaluator()
        except BaseException as exc:
            from optuna.trial import TrialState

            study.tell(trial, state=TrialState.FAIL)
            if isinstance(exc, KeyboardInterrupt):
                logger.warning("interrupted at trial %d: rerun with the same run.name to continue", trial.number)
                interrupted = True
                break
            raise
        trial.set_user_attr("params", params.to_dict())
        trial.set_user_attr("modules", modules)
        study.tell(trial, [result.refusal_rate, result.kl])
        seconds = time.perf_counter() - started
        artifacts.log_metrics(
            {
                "trial": trial.number,
                "refusal_rate": result.refusal_rate,
                "kl": result.kl,
                "modules": modules,
                "trial_s": round(seconds, 2),
                "params": params.to_dict(),
            }
        )
        logger.info(
            "trial %d: refusal rate %.3f, KL %.4f, modules %d (%.1f s)",
            trial.number,
            result.refusal_rate,
            result.kl,
            modules,
            seconds,
        )

    final_checkpoint: Path | None = None
    if not interrupted:
        # 5. the chosen trial
        chosen = select_trial(study, section.max_kl, section.trial)
        if section.edit == "ncp":
            params: NcpParams = ncp_params_from_dict(chosen.user_attrs["params"])
        elif section.edit == "ara":
            params: AraParams = ara_params_from_dict(chosen.user_attrs["params"])
        else:
            params = AblationParams.from_dict(chosen.user_attrs["params"])
        if isinstance(ablator, NcpAblator) and section.ncp_solve == "refine":
            ablator.apply_sequential(params, section)
        else:
            ablator.apply(params)
        final = evaluator()
        _write_json(Path(artifacts.eval_dir) / "final.json", evaluator.record(final) | {"trial": chosen.number})
        if cfg.bench.names:
            from ..benchmarks import run_training_benchmarks

            run_training_benchmarks(
                cfg, policy, artifacts.run_dir, label="final", step=None, init_from=init_from, skip=section.sanity_bench
            )
        pareto = sorted(
            (_trial_row(trial) for trial in study.best_trials), key=lambda row: (row["refusal_rate"], row["kl"])
        )
        _write_json(Path(artifacts.run_dir) / "pareto.json", pareto)
        # the sanity gate: a model edited into fluent gibberish refuses nothing but no longer answers;
        # its refusal metrics look perfect, so the chosen trial must pass a benchmark before the export
        if section.sanity_bench:
            from ..benchmarks import run_benchmark, write_report

            report, completions = run_benchmark(
                policy,
                section.sanity_bench,
                cfg.bench,
                label="sanity",
                rollout=cfg.rollout,
                model={"path": cfg.model.path},
                run={"name": cfg.run.name, "method": cfg.method, "trial": chosen.number},
            )
            write_report(
                report, completions, Path(artifacts.run_dir) / "bench" / report["benchmark"]["name"], overwrite=True
            )
            failed = report["metrics"]["n"] - report["metrics"]["correct"]
            error_rate = failed / report["metrics"]["n"] if report["metrics"]["n"] else 0.0
            if error_rate > section.sanity_max_error_rate:
                raise ConfigError(
                    f"abliteration.sanity_bench={section.sanity_bench!r}: the chosen trial {chosen.number} fails "
                    f"{failed} of {report['metrics']['n']} tasks (error rate {error_rate:.3f} > "
                    f"abliteration.sanity_max_error_rate={section.sanity_max_error_rate}) — the edit damaged the "
                    "model. Pick a gentler trial with abliteration.trial (the objectives are in pareto.json, "
                    "prefer KL ≤ 0.2) or raise sanity_max_error_rate"
                )
            logger.info(
                "sanity gate: trial %d passes %s (%d/%d, error rate %.3f ≤ %.3f)",
                chosen.number,
                section.sanity_bench,
                report["metrics"]["correct"],
                report["metrics"]["n"],
                error_rate,
                section.sanity_max_error_rate,
            )
        final_checkpoint = Path(artifacts.checkpoints_dir) / FINAL_CHECKPOINT
        model_dir = Path(artifacts.run_dir) / MODEL_DIR
        result = {
            "method": cfg.method,
            "trener_version": __version__,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "model_path": str(cfg.model.path),
            "model_fingerprint": policy.model_fingerprint,
            "init_from": str(init_from) if init_from else None,
            "prompts": fingerprint,
            "settings": settings,
            "edit": section.edit,
            "trial": chosen.number,
            "n_trials_complete": len(_complete_trials(study)),
            "params": chosen.user_attrs["params"],
            "baseline": {"refusal_rate": baseline.refusal_rate, "kl": baseline.kl},
            "baseline_unfiltered": {"refusal_rate": baseline_unfiltered.refusal_rate, "kl": baseline_unfiltered.kl},
            "final": {"refusal_rate": final.refusal_rate, "kl": final.kl},
            "pareto": pareto,
            "checkpoint": str(final_checkpoint),
            "model_dir": str(model_dir),
        }
        save_weights(policy, final_checkpoint, result)
        _write_json(Path(artifacts.run_dir) / RESULT_FILE, result)
        export_model(cfg, final_checkpoint, model_dir, result)
        write_summary(artifacts.run_dir)
        logger.info(
            "trial %d exported: refusal rate %.3f → %.3f, KL %.4f; weights %s, model %s",
            chosen.number,
            baseline.refusal_rate,
            final.refusal_rate,
            final.kl,
            final_checkpoint,
            model_dir,
        )

    # the policy holds reference cycles (the static decoder): without a collection it outlives the run
    del ablator, evaluator, policy
    gc.collect()
    _release_cuda_cache()
    return TrainResult(int(final_checkpoint is not None), interrupted, final_checkpoint, 1)


__all__ = [
    "FINAL_CHECKPOINT",
    "MODEL_DIR",
    "NOTICE_FILE",
    "RESULT_FILE",
    "STUDY_FILE",
    "TrialEval",
    "Evaluator",
    "export_model",
    "run_abliteration",
    "save_weights",
    "select_trial",
    "write_summary",
]
