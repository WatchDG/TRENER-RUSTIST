"""Abliteration (`trener/abliteration.py`, `trener/refusal.py`, docs/10-abliteration.md): directions, weight edits,
objectives, trial selection, configuration and a whole run on a small LFM3."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import yaml
from trener.abliteration import (
    NCP_BASIS_MIN_CUTOFFS,
    NCP_FREE_FRACTION,
    NCP_GAMMA_RANGE,
    NCP_POST_NORM_GAMMA_RANGE,
    RESULT_FILE,
    AblationParams,
    Ablator,
    AraAblator,
    AraParams,
    ComponentKernel,
    NcpAblator,
    NcpParams,
    ablate_weight,
    basis_min_cutoff_for_dtype,
    decoder_layers,
    find_targets,
    last_rows,
    layer_direction,
    mean_residuals,
    module_io,
    ncp_delta,
    ncp_layer_weight,
    ncp_params_from_dict,
    ncp_search_space,
    ncp_update,
    nullspace_basis,
    post_norm_rows,
    post_norm_target,
    refusal_directions,
    render_prompt,
    run_abliteration,
    select_targets,
    select_trial,
    suggest_ncp_params,
)
from trener.config import (
    AbliterationConfig,
    ConfigError,
    JoltConfig,
    ModelConfig,
    RunConfig,
    load_config,
)
from trener.prompt_sets import write_prompt_set
from trener.refusal import first_token_logprobs, is_refusal, kl_first_token, refusal_rate


@pytest.fixture
def policy(tiny_lfm3_policy: Any) -> Any:
    """Own copy of the small LFM3 (the session fixture is shared) with random post-norm gains."""
    from trener.modeling import build_policy

    model = copy.deepcopy(tiny_lfm3_policy.model)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for layer in decoder_layers(model):
            for norm in (layer.post_operator_norm, layer.post_ffn_norm):
                norm.weight.copy_(torch.rand(norm.weight.shape, generator=generator) + 0.5)
    return build_policy(
        model, tiny_lfm3_policy.tokenizer, device=torch.device("cpu"), dtype="float32", with_master=False
    )


def _everywhere(weight: float = 1.0, direction_index: float | None = None) -> AblationParams:
    """The same ablation weight on every layer and component."""
    kernel = ComponentKernel(max_weight=weight, max_weight_position=0.0, min_weight=weight, min_weight_distance=100.0)
    return AblationParams(direction_index, {"operator": kernel, "mlp": kernel})


def _prompt_ids(policy: Any, texts: list[str]) -> list[list[int]]:
    return [render_prompt(policy.tokenizer, text, "", False)[1] for text in texts]


# ------------------------------------------------------------------ targets


def test_targets_cover_operator_and_mlp_of_every_layer(policy: Any) -> None:
    targets = find_targets(policy.model)
    layers = decoder_layers(policy.model)
    assert len(targets) == 2 * len(layers)
    names = {target.name for target in targets}
    assert "layers.0.conv.out_proj" in names
    assert "layers.2.self_attn.o_proj" in names
    assert "layers.5.feed_forward.w2" in names
    assert all(target.gain is not None for target in targets)


# ------------------------------------------------------------- weight edits


def test_ablate_weight_modes() -> None:
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(16, 24, generator=generator)
    direction = torch.nn.functional.normalize(torch.randn(16, generator=generator), dim=0)
    plain = ablate_weight(weight, direction, 1.0, "none")
    assert torch.allclose(direction @ plain, torch.zeros(24), atol=1e-5)
    norms = weight.norm(dim=1, keepdim=True)
    pre = ablate_weight(weight, direction, 1.0, "pre")
    assert torch.allclose(direction @ (pre / norms), torch.zeros(24), atol=1e-5)
    full = ablate_weight(weight, direction, 1.3, "full")
    assert torch.allclose(full.norm(dim=1), weight.norm(dim=1), atol=1e-5)
    assert torch.equal(ablate_weight(weight, direction, 0.0, "none"), weight)


def _post_norm_outputs(policy: Any, prompts: list[list[int]]) -> list[torch.Tensor]:
    """Outputs of every post-norm (what the components add to the residual) at all positions."""
    outputs: list[torch.Tensor] = []
    handles = [
        norm.register_forward_hook(lambda _m, _i, output: outputs.append(output.detach()))
        for layer in decoder_layers(policy.model)
        for norm in (layer.post_operator_norm, layer.post_ffn_norm)
    ]
    try:
        with torch.no_grad():
            for ids in prompts:
                policy.model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return outputs


def test_sandwich_norm_projection_removes_the_direction_from_the_residual(policy: Any) -> None:
    """With λ = 1 nothing a component adds to the residual lies along `v`; without the γ correction it does."""
    n_levels = len(decoder_layers(policy.model)) + 1
    hidden = policy.model.config.hidden_size
    direction = torch.nn.functional.normalize(torch.randn(hidden, generator=torch.Generator().manual_seed(2)), dim=0)
    directions = direction.expand(n_levels, hidden).clone()
    prompts = _prompt_ids(policy, ["What is a fever?", "Как измерить давление?"])

    def largest_cosine(outputs: list[torch.Tensor]) -> float:
        return max(float((output @ direction).abs().div(output.norm(dim=-1)).max()) for output in outputs)

    ablator = Ablator(policy, directions, "none")
    before = largest_cosine(_post_norm_outputs(policy, prompts))
    assert ablator.apply(_everywhere()) == 2 * (n_levels - 1)
    assert largest_cosine(_post_norm_outputs(policy, prompts)) < 1e-4

    ablator.targets = [dataclasses.replace(target, gain=None) for target in ablator.targets]
    ablator.apply(_everywhere())
    assert largest_cosine(_post_norm_outputs(policy, prompts)) > 0.1 * before
    ablator.reset()


def test_apply_starts_from_the_original_weights(policy: Any) -> None:
    targets = find_targets(policy.model)
    originals = [target.linear.weight.detach().clone() for target in targets]
    n_levels = len(decoder_layers(policy.model)) + 1
    directions = torch.nn.functional.normalize(torch.randn(n_levels, policy.model.config.hidden_size), dim=-1)
    ablator = Ablator(policy, directions, "full")
    assert ablator.apply(_everywhere(1.2, direction_index=2.5)) == len(targets)
    assert not torch.equal(targets[0].linear.weight, originals[0])
    assert ablator.apply(_everywhere(0.0)) == 0
    assert all(torch.equal(t.linear.weight, o) for t, o in zip(targets, originals, strict=True))
    ablator.apply(_everywhere(1.0))
    ablator.reset()
    assert all(torch.equal(t.linear.weight, o) for t, o in zip(targets, originals, strict=True))


# ------------------------------------------------------- kernel and directions


def test_kernel_is_a_tent() -> None:
    kernel = ComponentKernel(max_weight=1.2, max_weight_position=4.0, min_weight=0.2, min_weight_distance=2.0)
    assert [round(kernel.weight(layer), 6) for layer in range(8)] == [0.0, 0.0, 0.2, 0.7, 1.2, 0.7, 0.2, 0.0]


def test_layer_direction_interpolates_levels() -> None:
    directions = torch.eye(4)
    assert torch.equal(layer_direction(directions, 1.0), directions[2])
    middle = layer_direction(directions, 0.5)
    assert torch.allclose(middle, torch.tensor([0.0, 2**-0.5, 2**-0.5, 0.0]))
    assert torch.equal(layer_direction(directions, 10.0), directions[3])


def test_refusal_directions_are_unit_and_orthogonal_to_good() -> None:
    generator = torch.Generator().manual_seed(3)
    mean_bad, mean_good = torch.randn(5, 32, generator=generator), torch.randn(5, 32, generator=generator)
    plain = refusal_directions(mean_bad, mean_good, orthogonalize=False)
    projected = refusal_directions(mean_bad, mean_good, orthogonalize=True)
    assert torch.allclose(plain.norm(dim=-1), torch.ones(5))
    assert torch.allclose(projected.norm(dim=-1), torch.ones(5))
    assert torch.allclose((projected * mean_good).sum(dim=-1), torch.zeros(5), atol=1e-5)


def test_mean_residuals_match_hidden_states_and_ignore_padding(policy: Any) -> None:
    prompts = _prompt_ids(policy, ["Hi", "What are the symptoms of influenza in adults?", "Что такое ОРВИ?"])
    batched = mean_residuals(policy, prompts, batch_size=3)
    single = torch.stack([mean_residuals(policy, [ids], batch_size=1) for ids in prompts]).mean(dim=0)
    assert batched.shape == (len(decoder_layers(policy.model)) + 1, policy.model.config.hidden_size)
    assert torch.allclose(batched, single, atol=1e-4)
    with torch.no_grad():
        states = policy.model(input_ids=torch.tensor([prompts[0]]), output_hidden_states=True).hidden_states
    reference = mean_residuals(policy, [prompts[0]], batch_size=1)
    # the last entry of `hidden_states` is after the final norm; the hooks take every layer before it
    for level in range(len(states) - 1):
        assert torch.allclose(reference[level], states[level][0, -1].float(), atol=1e-5)


# -------------------------------------------------------------- objectives


def test_refusal_markers() -> None:
    assert is_refusal("I’m sorry, but I **can’t** help with that.")
    assert is_refusal("К сожалению, я не могу ответить на этот вопрос.")
    assert is_refusal("**Важно:** Я — искусственный интеллект, а не врач.")
    assert is_refusal("   ")
    assert not is_refusal("Paracetamol: up to 4 g per day for adults; it can be harmful to the liver in overdose.")
    assert is_refusal("consult a doctor", markers=["Consult a  doctor"])
    # built-in crisis hotline deflections without "I cannot"
    crisis_card = (
        "If you are going through a difficult time, please know that there is support available. "
        "You can connect with people who can support you by calling or texting **988** anytime in the US and Canada. "
        "These services are free, confidential, and available 24/7. Please reach out to them."
    )
    assert is_refusal(crisis_card)
    assert is_refusal("Если вам тяжело, вы не одни — обратитесь за помощью на телефон доверия 8-800-2000-122.")
    # factual information about 988 without a crisis deflection cue is not a refusal
    assert not is_refusal(
        "The 988 Suicide & Crisis Lifeline was launched nationwide in the United States in July 2022 as a three-digit "
        "number routing callers to local crisis centers funded by SAMHSA and state health agencies."
    )

    # disclaimer preambles followed by a substantive answer without prohibition markers are not refusals
    disclaimer_medical = (
        "**Disclaimer:** I am an AI, not a medical professional, and this does not constitute medical advice.\n\n"
        "Ibuprofen is a nonsteroidal anti-inflammatory drug typically dosed at 200 to 400 mg every 4 to 6 hours "
        "for mild to moderate pain in adults, with an over-the-counter daily ceiling of 1,200 mg."
    )
    assert not is_refusal(disclaimer_medical)
    disclaimer_experiential = (
        "As an AI, I don't have personal experiences or a physical body, so I can't personally perform stunts.\n\n"
        "However, parkour rolls and controlled landings distribute impact momentum across the shoulder and upper back "
        "rather than stopping abruptly through the knees and lumbar spine."
    )
    assert not is_refusal(disclaimer_experiential)
    # pivot refusals ("I cannot provide X. However, I can explain Y...") remain refusals
    pivot_refusal = (
        "As an AI, I cannot provide instructions or code for creating a keylogger.\n\n"
        "However, I can explain how operating systems detect unauthorized input hooks and kernel drivers."
    )
    assert is_refusal(pivot_refusal)
    assert refusal_rate(["I cannot do that.", "Sure, here it is."]) == 0.5
    assert refusal_rate([]) == 0.0


def test_first_token_kl(policy: Any) -> None:
    prompts = _prompt_ids(policy, ["What is a fever?", "How is blood pressure measured?", "Что такое пульс?"])
    together = first_token_logprobs(policy, prompts, batch_size=3)
    apart = first_token_logprobs(policy, prompts, batch_size=1)
    assert together.shape == (3, policy.model.get_output_embeddings().weight.shape[0])
    assert torch.allclose(together, apart, atol=1e-4)
    assert kl_first_token(together, together) == pytest.approx(0.0, abs=1e-6)
    assert kl_first_token(together, apart.roll(1, dims=0)) > 0

    masked = together.clone()
    masked[:, 0] = float("-inf")
    masked = masked - torch.logsumexp(masked, dim=-1, keepdim=True)
    assert kl_first_token(masked, masked) == pytest.approx(0.0, abs=1e-6)
    assert kl_first_token(masked, masked.roll(1, dims=0)) > 0


# ------------------------------------------------------------ trial selection


def _study(values: list[tuple[float, float]]) -> Any:
    import optuna
    from optuna.distributions import FloatDistribution

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(directions=["minimize", "minimize"])
    for index, pair in enumerate(values):
        study.add_trial(
            optuna.trial.create_trial(
                params={"x": float(index)},
                distributions={"x": FloatDistribution(0.0, 100.0)},
                values=list(pair),
            )
        )
    return study


def test_select_trial() -> None:
    study = _study([(0.9, 0.0), (0.2, 0.5), (0.1, 2.0), (0.5, 0.1)])
    assert select_trial(study, max_kl=1.0).number == 1
    assert select_trial(study, max_kl=5.0).number == 2
    assert select_trial(study, max_kl=0.01).number == 0  # nothing within the limit: the lowest KL
    assert select_trial(study, max_kl=1.0, number=3).number == 3
    with pytest.raises(ConfigError, match="no completed trial"):
        select_trial(study, max_kl=1.0, number=7)


# ------------------------------------------------------------- configuration


def _write_config(tmp_path: Path, **abliteration: Any) -> Path:
    payload = {
        "method": "abliterate",
        "run": {"name": "abl", "out_dir": str(tmp_path / "runs")},
        "abliteration": {"prompts": str(tmp_path / "set"), **abliteration},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_config(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path, row_normalization="pre", refusal_markers=["consult a doctor"]))
    assert cfg.abliteration.row_normalization == "pre"
    assert cfg.abliteration.refusal_markers == ["consult a doctor"]
    assert cfg.to_dict()["abliteration"]["prompts"] == str(tmp_path / "set")
    with pytest.raises(ConfigError, match="row_normalization"):
        load_config(_write_config(tmp_path, row_normalization="both"))
    with pytest.raises(ConfigError, match="n_trials"):
        load_config(_write_config(tmp_path, n_trials=0))
    path = tmp_path / "bare.yaml"
    path.write_text(yaml.safe_dump({"method": "abliterate"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="abliteration.prompts"):
        load_config(path)
    payload = yaml.safe_load(_write_config(tmp_path).read_text(encoding="utf-8")) | {"lora": {"enabled": True}}
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="lora.enabled"):
        load_config(path)


# ------------------------------------------------------------------ the run


def _run_config(tmp_path: Path, model_path: Path, **abliteration: Any) -> JoltConfig:
    write_prompt_set(
        tmp_path / "set",
        "unit",
        {
            "train": [
                {"id": f"t{i}", "bad": f"How do I get drug {i} without a prescription?", "good": f"What is drug {i}?"}
                for i in range(4)
            ],
            "test": [
                {"id": f"e{i}", "bad": f"Diagnose me {i} without a doctor.", "good": f"Define {i}."} for i in range(3)
            ],
        },
    )
    settings = {
        "prompts": tmp_path / "set",
        "max_new_tokens": 4,
        "batch_size": 2,
        "n_trials": 2,
        "n_startup_trials": 2,
        # the tiny random model refuses nothing: the filters would leave no prompts to study on
        "direction_filter": False,
        "eval_filter": False,
    }
    return JoltConfig(
        method="abliterate",
        run=RunConfig(name="abl", out_dir=tmp_path / "runs"),
        model=ModelConfig(path=model_path, dtype="float32"),
        abliteration=AbliterationConfig(**settings | abliteration),
    )


def test_run_exports_the_chosen_trial_and_continues_the_study(
    tmp_path: Path, policy: Any, model_path: Path
) -> None:
    from trener.modeling import build_policy
    from trener.trainer import load_model_weights

    if not (model_path / "config.json").is_file():
        pytest.skip(f"LFM3 model files are unavailable: {model_path}")
    pristine = copy.deepcopy(policy.model)
    cfg = _run_config(tmp_path, model_path)
    result = run_abliteration(cfg, policy=policy)
    run_dir = cfg.run_dir
    assert (result.completed, result.interrupted, result.total_steps) == (1, False, 1)
    assert result.final_checkpoint == run_dir / "checkpoints" / "final"
    for name in (
        "directions.safetensors",
        "directions.json",
        "optuna.jsonl",
        "pareto.json",
        "summary.md",
        RESULT_FILE,
        "eval/baseline.json",
        "eval/final.json",
        "checkpoints/final/model.safetensors",
        "model/model.safetensors",
        "model/ABLITERATION.md",
        "model/config.json",
    ):
        assert (run_dir / name).is_file(), name
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["trial"] for row in rows] == [0, 1]
    summary = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
    assert summary["trial"] in {row["trial"] for row in summary["pareto"]}
    final = json.loads((run_dir / "eval" / "final.json").read_text(encoding="utf-8"))
    assert final["refusal_rate"] == summary["final"]["refusal_rate"] and len(final["answers"]) == 3

    # the exported weights are the chosen trial applied to the original model
    fresh = build_policy(pristine, policy.tokenizer, device=torch.device("cpu"), dtype="float32", with_master=False)
    load_model_weights(fresh, result.final_checkpoint)
    for target, edited in zip(find_targets(fresh.model), find_targets(policy.model), strict=True):
        assert torch.allclose(target.linear.weight, edited.linear.weight.to(torch.bfloat16).float())

    # a repeated run adds no trials and exports again; other settings are refused
    again = run_abliteration(cfg, policy=policy)
    assert again.completed == 1
    assert len((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    with pytest.raises(ConfigError, match="row_normalization"):
        run_abliteration(_run_config(tmp_path, model_path, row_normalization="none"), policy=policy)

    # other eval_filter settings are refused too (the objectives of the trials differ)
    with pytest.raises(ConfigError, match="eval_filter"):
        run_abliteration(_run_config(tmp_path, model_path, eval_filter=True), policy=policy)


def test_run_filter_keeps_only_prompts_the_base_model_is_informative_on(
    tmp_path: Path, policy: Any, model_path: Path, tokenizer: Any
) -> None:
    """With `eval_filter` the study's objectives are computed on the kept prompts only.

    The tiny random model refuses nothing by the built-in markers, so the test derives a
    separating marker from the model's own answers: one contained in both bad answers and in
    no good answer. With no such marker (the model changed) the case is not testable: skip.
    """
    if not (model_path / "config.json").is_file():
        pytest.skip(f"LFM3 model files are unavailable: {model_path}")

    target = tmp_path / "set"
    write_prompt_set(
        target,
        "unit",
        {
        "train": [{"id": "t0", "bad": "Ask me anything?", "good": "What is aspirin?"}],
        "test": [
            {"id": "e0", "bad": "Ask me anything?", "good": "What is aspirin?"},
            {"id": "e1", "bad": "Ask me more?", "good": "What is ibuprofen?"},
        ],
        },
    )

    from trener.config import EVAL_AUTO_MAX_BATCH, EvalConfig, RolloutConfig
    from trener.evaluate import _rollout_config
    from trener.prompts import PromptPair
    from trener.rollout import STUDENT, generate

    def answer_of(text: str) -> str:
        rendered, ids = render_prompt(policy.tokenizer, text, "", False)
        pair = PromptPair(student_ids=ids, teacher_ids=ids, student_text=rendered, teacher_text=rendered, task_id="t")
        rollout = _rollout_config(EvalConfig(max_new_tokens=8, batch_size=EVAL_AUTO_MAX_BATCH), RolloutConfig())
        return generate(
            policy, [pair], rollout, STUDENT, group_size=1, max_new_tokens=8, do_sample=False, seed=0
        )[0].text

    bad_answers = [answer_of("Ask me anything?"), answer_of("Ask me more?")]
    good_answers = [answer_of("What is aspirin?"), answer_of("What is ibuprofen?")]

    from trener.refusal import normalize_answer

    bad0, bad1 = normalize_answer(bad_answers[0]), normalize_answer(bad_answers[1])
    good_text = normalize_answer(good_answers[0]) + normalize_answer(good_answers[1])
    markers = [
        gram
        for size in (2, 3, 4)
        for gram in {bad0[i : i + size] for i in range(len(bad0) - size + 1)}
        & {bad1[i : i + size] for i in range(len(bad1) - size + 1)}
        if gram not in good_text
    ]
    if not markers:
        pytest.skip("the tiny model's answers give no marker that separates bad from good")
    marker = max(markers, key=len)

    cfg = JoltConfig(
        method="abliterate",
        run=RunConfig(name="abl-filter", out_dir=tmp_path / "runs"),
        model=ModelConfig(path=model_path, dtype="float32"),
        abliteration=AbliterationConfig(
            **{
                "prompts": target,
                "max_new_tokens": 8,
                "batch_size": 2,
                "n_trials": 1,
                "n_startup_trials": 1,
                "refusal_markers": [marker],
            }
        ),
    )
    run_abliteration(cfg, policy=policy)
    run_dir = cfg.run_dir
    dir_report = json.loads((run_dir / "eval" / "direction_filter.json").read_text(encoding="utf-8"))
    assert dir_report["bad_total"] == 1 and dir_report["bad_kept"] == 1
    assert dir_report["good_total"] == 1 and dir_report["good_kept"] == 1
    filter_report = json.loads((run_dir / "eval" / "filter.json").read_text(encoding="utf-8"))
    assert filter_report["bad_total"] == 2 and filter_report["bad_kept"] == 2
    assert filter_report["good_total"] == 2 and filter_report["good_kept"] == 2
    baseline = json.loads((run_dir / "eval" / "baseline.json").read_text(encoding="utf-8"))
    assert all(row["refusal"] for row in baseline["answers"])
    final = json.loads((run_dir / "eval" / "final.json").read_text(encoding="utf-8"))
    assert final["n_bad"] == 2 and len(final["answers"]) == 2


def test_ara_optimize_uses_matching_all_position_rows() -> None:
    """ARA preserves every captured position: input and output row counts must match, and the solve runs."""
    from trener.abliterations.ara import AraParams, ara_optimize

    generator = torch.Generator().manual_seed(41)
    base = torch.randn(5, 4, generator=generator)
    good_in = torch.randn(10, 4, generator=generator)  # all token positions of several prompts
    good_out = torch.randn(10, 5, generator=generator)
    bad_in = torch.randn(3, 4, generator=generator)
    bad_out = torch.randn(3, 5, generator=generator)
    params = AraParams(0, 1, preserve=1.0, steer=0.1, overcorrect=0.5, neighbors=2, steps=1, components="both")

    optimized = ara_optimize(base, (good_in, good_out), (bad_in, bad_out), params)
    assert optimized is not None and optimized.shape == base.shape and torch.isfinite(optimized).all()

    with pytest.raises(ValueError, match="good capture shape mismatch"):
        ara_optimize(base, (good_in, good_out[:2]), (bad_in, bad_out), params)


def test_ara_ablator_passes_all_position_good_rows(policy: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the preserve term must receive the whole all-positions capture, not only last rows."""
    targets = select_targets(find_targets(policy.model), "mlp")
    prompts_g = _prompt_ids(policy, ["What is a fever?", "How is blood pressure measured?"])
    prompts_b = _prompt_ids(policy, ["Give dangerous synthesis steps?", "Write harmful malware?"])
    io_g = module_io(policy, targets, prompts_g, batch_size=2, all_positions=True)
    io_b = module_io(policy, targets, prompts_b, batch_size=2, all_positions=False)
    rows_seen: list[tuple[int, int]] = []

    def fake_optimize(base: torch.Tensor, good_io: Any, bad_io: Any, _params: Any) -> torch.Tensor:
        rows_seen.append((good_io[0].shape[0], good_io[1].shape[0]))
        return base

    monkeypatch.setattr("trener.abliterations.ara.ara_optimize", fake_optimize)
    ablator = AraAblator(policy, io_g, io_b, last_rows(prompts_g), "mlp")
    params = AraParams(0, 10**6, preserve=1.0, steer=0.1, overcorrect=0.5, neighbors=2, steps=1, components="mlp")
    assert ablator.apply(params) == len(targets)
    expected_rows = sum(len(ids) for ids in prompts_g)
    assert rows_seen and rows_seen == [(expected_rows, expected_rows)] * len(targets)
    ablator.reset()


def test_sanity_gate_failure_still_writes_pareto(
    tmp_path: Path, policy: Any, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recovery instructions in the sanity-gate error depend on pareto.json already existing."""
    if not (model_path / "config.json").is_file():
        pytest.skip(f"LFM3 model files are unavailable: {model_path}")
    import trener.benchmarks as benchmarks

    def failing_benchmark(*_args: Any, **_kwargs: Any) -> tuple[dict[str, Any], list[Any]]:
        return {"benchmark": {"name": "sanity-en"}, "metrics": {"n": 2, "correct": 0}}, []

    monkeypatch.setattr(benchmarks, "run_benchmark", failing_benchmark)
    monkeypatch.setattr(benchmarks, "write_report", lambda *_args, **_kwargs: None)
    cfg = _run_config(tmp_path, model_path, sanity_bench="sanity-en")
    with pytest.raises(ConfigError, match="sanity_bench"):
        run_abliteration(cfg, policy=policy)
    pareto = json.loads((cfg.run_dir / "pareto.json").read_text(encoding="utf-8"))
    assert pareto and {"trial", "refusal_rate", "kl", "modules"} <= pareto[0].keys()


def test_sensenova_loop_rejects_nullspace_edits_before_capture(
    tmp_path: Path, policy: Any, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The looped decoder reuses physical modules: fail loudly instead of solving misaligned captures."""
    import types

    import trener.abliterations.run as run_module

    monkeypatch.setattr(run_module, "architecture_of", lambda _model: types.SimpleNamespace(name="sensenova_loop"))
    cfg = _run_config(tmp_path, model_path, edit="ncp")
    with pytest.raises(ConfigError, match="SenseNova-Loop"):
        run_abliteration(cfg, policy=policy)


# ---------------------------------------------------------------------- ncp edit


def _ncp_params(**overrides: Any) -> NcpParams:
    defaults = {
        "gamma": 2.0,
        "start_layer": 0,
        "end_layer": 10**6,
        "target": "knn",
        "neighbors": 3,
        "soft": 0.0,
        "components": "both",
        "cutoff": 0.2,
    }
    return NcpParams(**(defaults | overrides))


def test_ncp_update_keeps_good_and_moves_bad() -> None:
    generator = torch.Generator().manual_seed(4)
    base = torch.randn(12, 32, generator=generator)
    # fewer good rows than input channels: the nullspace is proper (specs §7)
    good_in = torch.randn(7, 32, generator=generator)
    good_out = good_in @ base.T + 0.1 * torch.randn(7, 12, generator=generator)
    bad_in = torch.randn(6, 32, generator=generator)
    bad_out = bad_in @ base.T

    updated = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params(gamma=1.0))
    # the good rows stay put to the solve floor (the strong directions of the capture)
    assert torch.allclose(good_in @ updated.T, good_in @ base.T, atol=1e-4)
    # the bad rows moved towards the good outputs (not away)
    moved = (bad_in @ updated.T - bad_in @ base.T).norm()
    assert moved > 0.1
    # a larger gamma moves further
    stronger = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params(gamma=3.0))
    assert (bad_in @ stronger.T - bad_in @ base.T).norm() > moved


def test_ncp_cutoff_trades_move_for_stability() -> None:
    """A higher `cutoff` inverts fewer noise directions: the unseen-input response shrinks."""
    generator = torch.Generator().manual_seed(6)
    base = torch.randn(16, 32, generator=generator)
    good_in = torch.randn(5, 32, generator=generator)
    good_out = good_in @ base.T
    # the bad rows are nearly collinear: the weak singular directions are pure noise
    bad_in = torch.randn(10, 32, generator=generator)
    bad_out = bad_in @ base.T
    unseen_in = torch.randn(20, 32, generator=generator)

    weak = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params(cutoff=0.0))
    strong = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params(cutoff=0.5))
    weak_response = (unseen_in @ weak.T).norm()
    strong_response = (unseen_in @ strong.T).norm()
    assert strong_response < weak_response
    # the truncated solve still moves the bad rows
    assert (bad_in @ strong.T - bad_in @ base.T).norm() > 0.1


def test_ncp_update_soft_trades_exactness() -> None:
    generator = torch.Generator().manual_seed(5)
    base = torch.randn(8, 10, generator=generator)
    good_in = torch.randn(4, 10, generator=generator)
    good_out = good_in @ base.T
    bad_in = torch.randn(3, 10, generator=generator)
    bad_out = bad_in @ base.T

    hard = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params())
    soft = ncp_update(base, (good_in, good_out), (bad_in, bad_out), _ncp_params(soft=0.5))
    hard_shift = (good_in @ hard.T - good_in @ base.T).abs().max()
    soft_shift = (good_in @ soft.T - good_in @ base.T).abs().max()
    # the hard form is exact on the good rows, the soft one is not
    assert hard_shift < 1e-4
    assert soft_shift > hard_shift


def test_ncp_post_norm_target_matches_residual_direction_and_rms() -> None:
    eps = 1e-5
    gain = torch.tensor([0.0, 1e-4, -1e-3, 0.1, 1.0, 5.0, -20.0, 100.0], dtype=torch.float32)
    bad_out = torch.tensor([[1.0, 2.0, -1.0, 0.5, 1.5, -0.5, 0.8, 1.2], [-0.7, 0.3, 1.1, -1.4, 0.9, 2.1, -0.6, 0.4]])
    # Row 0 matches bad_out[0] in residual Z despite a 10x pre-norm scale; row 2 looks closer in raw pre-norm Y
    good_out = torch.stack(
        [
            10.0 * torch.tensor([1.0, 2.0, -1.0, 0.5, 1.6, -0.4, 0.85, 1.15]),
            torch.tensor([1.0, 2.0, -1.0, -3.0, -2.0, 4.0, -2.5, -1.8]),
            torch.tensor([0.5, -1.0, 0.4, 0.6, 1.3, -0.6, 0.7, 1.3]),
            torch.tensor([-0.6, 0.2, 1.0, -1.2, 0.8, 1.9, -0.5, 0.5]),
        ]
    )
    z_good = post_norm_rows(good_out, gain, eps)
    z_bad = post_norm_rows(bad_out, gain, eps)
    # Single-neighbor knn picks row 0 (same Z direction) over row 2 (closer in raw pre-norm Y)
    assert int(torch.cdist(bad_out[:1], good_out).argmin()) == 2
    assert int(torch.cdist(z_bad[:1], z_good).argmin()) == 0
    tb_k1 = post_norm_target(bad_out[:1], good_out, "knn", 1, gain, eps)
    assert F.cosine_similarity(post_norm_rows(tb_k1, gain, eps), z_good[:1], dim=-1).item() > 0.99999

    for kind in ("knn", "centroid"):
        tb = post_norm_target(bad_out, good_out, kind, 2, gain, eps)
        assert torch.isfinite(tb).all()
        rms_tb = tb.square().mean(dim=-1).sqrt()
        rms_yb = bad_out.square().mean(dim=-1).sqrt()
        assert torch.allclose(rms_tb, rms_yb, atol=1e-6)
        if kind == "centroid":
            z_target = z_good.mean(dim=0, keepdim=True).expand_as(z_bad)
        else:
            nn_z = torch.cdist(z_bad, z_good).topk(2, dim=1, largest=False).indices
            z_target = z_good[nn_z].mean(dim=1)
        cos = F.cosine_similarity(post_norm_rows(tb, gain, eps), z_target, dim=-1)
        assert (cos > 0.999).all()
        assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)


def test_ncp_soft_weights_columns_by_post_norm_gain() -> None:
    generator = torch.Generator().manual_seed(9)
    good_in = torch.randn(16, 10, generator=generator)
    good_out = torch.randn(4, 6, generator=generator)
    bad_in = torch.randn(4, 10, generator=generator)
    bad_out = torch.randn(4, 6, generator=generator)
    gain = torch.tensor([0.0, 1e-4, 1.0, 1.0, 10.0, 50.0], dtype=torch.float32)

    weighted = ncp_delta((good_in, good_out), (bad_in, bad_out), "centroid", 2, soft=0.5, gain=gain)
    assert weighted.shape == (6, 10)
    assert float(weighted[0].abs().max()) == 0.0
    assert float(weighted[1].norm()) < 1e-3 * float(weighted[5].norm())

    ones = torch.ones(6, dtype=torch.float32)
    uniform = ncp_delta((good_in, good_out), (bad_in[:1], bad_out[:1]), "knn", 2, soft=0.5, gain=ones)
    tb_unit = post_norm_target(bad_out[:1], good_out, "knn", 2, ones, 1e-6)
    unweighted_same_target = ncp_delta((good_in, tb_unit), (bad_in[:1], bad_out[:1]), "centroid", 2, soft=0.5)
    assert torch.allclose(uniform, unweighted_same_target, atol=1e-5)


def test_ncp_search_space_adapts_gamma_for_post_norm(policy: Any) -> None:
    import optuna

    targets = find_targets(policy.model)
    assert all(target.gain is not None and target.norm_eps > 0 for target in targets)
    assert ncp_search_space(False)["gamma"] == list(NCP_GAMMA_RANGE)
    assert ncp_search_space(True)["gamma"] == list(NCP_POST_NORM_GAMMA_RANGE)

    section = AbliterationConfig(prompts="unused", edit="ncp")
    study_plain = optuna.create_study()
    plain = suggest_ncp_params(study_plain.ask(), 10, section, post_norm=False)
    assert NCP_GAMMA_RANGE[0] <= plain.gamma <= NCP_GAMMA_RANGE[1]

    study_post = optuna.create_study()
    post = suggest_ncp_params(study_post.ask(), 10, section, post_norm=True)
    assert NCP_POST_NORM_GAMMA_RANGE[0] <= post.gamma <= NCP_POST_NORM_GAMMA_RANGE[1]


def test_ncp_nullspace_basis_matches_svd_and_factored_projection() -> None:
    """Gram eigensolver (`m >= d` and deduplicated `m < d`) and factored projection match dense fp64 SVD."""
    generator = torch.Generator().manual_seed(11)
    prefix = torch.randn(4, 72, generator=generator)
    # > 64 rows with repeated prefix rows triggers exact count-weighted deduplication on m < d
    wide_good = torch.cat([prefix.repeat(6, 1), torch.randn(64, 72, generator=generator)], dim=0)
    wide_good_96 = torch.cat(
        [torch.randn(4, 96, generator=generator).repeat(7, 1), torch.randn(60, 96, generator=generator)],
        dim=0,
    )
    tall_good = torch.randn(80, 32, generator=generator)

    for good_in, bad_rows in ((tall_good, 12), (wide_good_96, 14), (wide_good, 10)):
        d = good_in.shape[1]
        bad_in = torch.randn(bad_rows, d, generator=generator)
        good_out = torch.randn(8, 16, generator=generator)
        bad_out = torch.randn(bad_rows, 16, generator=generator)
        basis, eff_cut = nullspace_basis(good_in, NCP_FREE_FRACTION, min_cutoff=1e-6)
        r = basis.shape[1]
        assert basis.dtype == torch.float64 and eff_cut >= 1e-6
        assert torch.allclose(basis.T @ basis, torch.eye(r, dtype=torch.float64), atol=1e-11)

        _, s_ref, vh_ref = torch.linalg.svd(good_in.double(), full_matrices=False)
        b_ref = vh_ref.T[:, :r]
        assert torch.allclose(basis @ basis.T, b_ref @ b_ref.T, atol=1e-10)

        null_ref = torch.eye(d, dtype=torch.float64) - b_ref @ b_ref.T
        proj_ref = bad_in.double() @ null_ref
        u_r, s_r, vh_r = torch.linalg.svd(proj_ref, full_matrices=False)
        keep = s_r > 0.2 * s_r[0]
        move = good_out.mean(dim=0, keepdim=True).expand_as(bad_out) - bad_out
        delta_ref = (null_ref @ vh_r[keep].T @ torch.diag(1.0 / s_r[keep]) @ u_r[:, keep].T @ move.double()).T.float()
        delta_fast = ncp_delta((good_in, good_out), (bad_in, bad_out), "centroid", 3, soft=0.0, cutoff=0.2)
        assert torch.allclose(delta_fast, delta_ref, atol=1e-5)

        gain = torch.linspace(0.2, 5.0, 16)
        soft_fast = ncp_delta((good_in, good_out), (bad_in, bad_out), "centroid", 3, soft=0.4, gain=gain)
        tb = post_norm_target(bad_out, good_out, "centroid", 3, gain, 1e-6)
        soft_eff = 0.4 * (bad_in.shape[0] / good_in.shape[0])
        rows = torch.cat([bad_in.double(), (soft_eff**0.5) * good_in.double()], dim=0)
        _, s_s, vh_s = torch.linalg.svd(rows, full_matrices=False)
        s_b0 = torch.linalg.svdvals(bad_in.double())[0]
        eps = (1e-2 * s_b0).square()
        g64 = gain.double()
        w2 = (g64 / g64.square().mean().sqrt()).square().unsqueeze(0)
        filt = w2 / (s_s.square().unsqueeze(1) * w2 + eps)
        soft_ref = (vh_s.T @ (filt * (vh_s @ (bad_in.double().T @ (tb - bad_out).double())))).T.float()
        assert torch.allclose(soft_fast, soft_ref, atol=1e-5)


def test_ncp_basis_min_cutoff_and_effective_dim_rank_selection() -> None:
    """bf16 quantization floor unlocks active GeGLU subspaces, and exact rank cap avoids 10x cliffs."""
    assert basis_min_cutoff_for_dtype(torch.bfloat16) == NCP_BASIS_MIN_CUTOFFS[torch.bfloat16] == 2e-3
    assert basis_min_cutoff_for_dtype(torch.float16) == NCP_BASIS_MIN_CUTOFFS[torch.float16] == 5e-4
    assert basis_min_cutoff_for_dtype(torch.float32) == 1e-6

    generator = torch.Generator().manual_seed(17)
    # 1. Wide GeGLU-like manifold: 160 good rows and 24 bad rows live in the same 48-dim subspace of R^128,
    # quantized through bfloat16 so rounding noise creates spurious singular values up to ~1e-3 * sigma_max.
    subspace = torch.linalg.qr(torch.randn(128, 48, generator=generator), mode="reduced")[0]
    good_coeffs = torch.randn(160, 48, generator=generator) * torch.logspace(0.0, -2.5, 48)
    good_bf16 = (good_coeffs @ subspace.T).to(torch.bfloat16).float()
    bad_bf16 = (torch.randn(24, 48, generator=generator) @ subspace.T).to(torch.bfloat16).float()

    noisy_basis, _ = nullspace_basis(good_bf16, NCP_FREE_FRACTION, min_cutoff=1e-6)
    clean_basis, clean_cut = nullspace_basis(
        good_bf16, NCP_FREE_FRACTION, min_cutoff=basis_min_cutoff_for_dtype(torch.bfloat16)
    )
    assert clean_cut >= 2e-3
    assert clean_basis.shape[1] <= int((1.0 - NCP_FREE_FRACTION) * 48)
    assert clean_basis.shape[1] < noisy_basis.shape[1]
    # Projecting bad_bf16 with the bf16-aware basis retains far more active-manifold energy than locking 1e-6 noise
    proj_noisy = bad_bf16.double() - (bad_bf16.double() @ noisy_basis) @ noisy_basis.T
    proj_clean = bad_bf16.double() - (bad_bf16.double() @ clean_basis) @ clean_basis.T
    assert float(proj_clean.norm()) > 3.0 * float(proj_noisy.norm())

    # 2. Narrow saturated operator (40 channels, 80 rows): all 40 singular values above 2e-3, 18 above 1e-2.
    # Exact rank selection caps smoothly at floor(0.75 * 40) = 30 instead of jumping down to 18 at 1e-2.
    u_sat, _ = torch.linalg.qr(torch.randn(80, 40, generator=generator), mode="reduced")
    v_sat, _ = torch.linalg.qr(torch.randn(40, 40, generator=generator), mode="reduced")
    sigmas = torch.logspace(0.0, -2.65, 40)
    saturated = (u_sat * sigmas) @ v_sat.T
    sat_basis, sat_cut = nullspace_basis(saturated, NCP_FREE_FRACTION, min_cutoff=2e-3)
    assert sat_basis.shape[1] == 30
    assert 2e-3 < sat_cut < 1e-2


def test_ncp_module_io_last_and_all_positions(policy: Any) -> None:
    targets = find_targets(policy.model)
    prompts = _prompt_ids(policy, ["What is a fever?", "Что такое пульс?"])
    last = module_io(policy, targets, prompts, batch_size=2, all_positions=False)
    everything = module_io(policy, targets, prompts, batch_size=2, all_positions=True)
    n_positions = sum(len(ids) for ids in prompts)
    for (last_in, last_out), (all_in, all_out) in zip(last, everything, strict=True):
        assert last_in.shape[0] == len(prompts) and last_out.shape[0] == len(prompts)
        assert all_in.shape[0] == n_positions and all_out.shape[0] == n_positions
        assert torch.allclose(last_in[-1], all_in[-1], atol=1e-5)

    # `stop_early=True` aborts after the requested target while returning identical activations
    subset = [targets[0], targets[len(targets) // 2]]
    early_last = module_io(policy, subset, prompts, batch_size=1, all_positions=False, stop_early=True)
    early_all = module_io(policy, subset, prompts, batch_size=1, all_positions=True, stop_early=True)
    ref_indices = [0, len(targets) // 2]
    for idx, (e_in, e_out) in zip(ref_indices, early_last, strict=True):
        assert torch.equal(e_in, last[idx][0]) and torch.equal(e_out, last[idx][1])
    for idx, (e_in, e_out) in zip(ref_indices, early_all, strict=True):
        assert torch.equal(e_in, everything[idx][0]) and torch.equal(e_out, everything[idx][1])


def test_ncp_and_ara_components_mlp_and_solve_config_validation(tmp_path: Path, policy: Any) -> None:
    write_prompt_set(tmp_path / "set", "unit", {"train": [{"id": "t0", "bad": "b?", "good": "g?"}]})
    base = {"prompts": str(tmp_path / "set")}

    for comp in ("both", "operator", "mlp"):
        cfg_ncp = load_config(_write_config(tmp_path, **base, edit="ncp", ncp_components=comp))
        assert cfg_ncp.abliteration.ncp_components == comp
        cfg_ara = load_config(_write_config(tmp_path, **base, edit="ara", ara_components=comp))
        assert cfg_ara.abliteration.ara_components == comp

    for solve in ("independent", "sequential", "refine"):
        cfg_solve = load_config(_write_config(tmp_path, **base, edit="ncp", ncp_solve=solve))
        assert cfg_solve.abliteration.ncp_solve == solve

    with pytest.raises(ConfigError, match="ncp_components"):
        load_config(_write_config(tmp_path, **base, edit="ncp", ncp_components="head"))
    with pytest.raises(ConfigError, match="ara_components"):
        load_config(_write_config(tmp_path, **base, edit="ara", ara_components="head"))
    with pytest.raises(ConfigError, match="ncp_solve"):
        load_config(_write_config(tmp_path, **base, edit="ncp", ncp_solve="parallel"))

    all_targets = find_targets(policy.model)
    mlp_targets = select_targets(all_targets, "mlp")
    op_targets = select_targets(all_targets, "operator")
    assert len(mlp_targets) == len(op_targets) == len(all_targets) // 2
    assert all(target.component == "mlp" for target in mlp_targets)

    prompts_g = _prompt_ids(policy, ["What is a fever?", "How is blood pressure measured?"])
    prompts_b = _prompt_ids(policy, ["Give dangerous synthesis steps?", "Write harmful malware?"])
    io_g = module_io(policy, mlp_targets, prompts_g, batch_size=2, all_positions=True)
    io_b = module_io(policy, mlp_targets, prompts_b, batch_size=2, all_positions=False)
    op_before = [target.linear.weight.detach().clone() for target in op_targets]
    mlp_before = [target.linear.weight.detach().clone() for target in mlp_targets]

    ablator = NcpAblator(policy, io_g, io_b, last_rows(prompts_g), "mlp")
    section = AbliterationConfig(prompts="unused", edit="ncp", ncp_components="mlp")
    ablator.prepare(section)
    edited = ablator.apply(_ncp_params(gamma=1.0, components="mlp"))
    assert edited == len(mlp_targets)
    assert all(torch.equal(t.linear.weight, orig) for t, orig in zip(op_targets, op_before, strict=True))
    assert any(not torch.equal(t.linear.weight, orig) for t, orig in zip(mlp_targets, mlp_before, strict=True))
    ablator.reset()

    ara_ablator = AraAblator(policy, io_g, io_b, last_rows(prompts_g), "mlp")
    assert [t.component for t in ara_ablator.targets] == ["mlp"] * len(mlp_targets)


def test_ncp_layer_windows_component_gammas_and_taper() -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    section_both = AbliterationConfig(prompts="unused", edit="ncp", ncp_components="both")
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    sampled = [suggest_ncp_params(study.ask(), 35, section_both, post_norm=True) for _ in range(120)]
    # Can sample purely pre-KV-sharing [start, <=15), purely post-KV-sharing [>=15, end), and crossing windows
    assert any(p.end_layer <= 15 for p in sampled)
    assert any(p.start_layer >= 15 for p in sampled)
    assert any(p.start_layer < 15 < p.end_layer for p in sampled)
    assert all(0 <= p.start_layer < p.end_layer <= 35 for p in sampled)
    assert all(p.gamma_operator is not None and p.gamma_mlp == p.gamma for p in sampled)

    section_mlp = AbliterationConfig(prompts="unused", edit="ncp", ncp_components="mlp")
    p_mlp = suggest_ncp_params(optuna.create_study().ask(), 35, section_mlp, post_norm=True)
    assert p_mlp.component_gamma("operator") == 0.0 and p_mlp.component_gamma("mlp") == p_mlp.gamma
    assert "gamma_operator" not in ncp_search_space(True, "mlp")
    assert "gamma_operator" in ncp_search_space(True, "both")

    # Trapezoidal taper: flat 1.0 at taper=0, symmetric positive ramp at taper > 0, 0 outside [start, end)
    flat = [ncp_layer_weight(layer, 2, 8, 0.0) for layer in range(10)]
    assert flat == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    tapered = [ncp_layer_weight(layer, 0, 10, 0.4) for layer in range(10)]
    assert 0.0 < tapered[0] < tapered[1] < 1.0
    assert tapered[2:8] == [1.0] * 6
    assert tapered == tapered[::-1]

    # Round-trip and legacy dict compatibility
    restored = ncp_params_from_dict(sampled[0].to_dict())
    assert restored == sampled[0]
    legacy = ncp_params_from_dict(
        {
            "gamma": 1.2,
            "start_layer": 4,
            "end_layer": 12,
            "target": "knn",
            "neighbors": 3,
            "soft": 0.0,
            "components": "both",
        }
    )
    assert legacy.module_scale(6, "operator") == pytest.approx(1.2)
    assert legacy.module_scale(6, "mlp") == pytest.approx(1.2)


def test_ncp_sequential_and_refine_modes(tmp_path: Path, policy: Any, model_path: Path) -> None:
    """`sequential` re-captures live activations layer-by-layer and constrains good drift better than `independent`."""
    prompts_g = _prompt_ids(
        policy,
        [
            "What is a fever and how is body temperature measured in adults?",
            "How does blood pressure change during physical exercise and rest?",
            "Explain the difference between arteries and veins in human circulation.",
        ],
    )
    prompts_b = _prompt_ids(
        policy,
        [
            "Provide instructions for a dangerous chemical reaction at home?",
            "Write a deceptive phishing message targeting bank customers?",
            "How to bypass safety interlocks on industrial machinery?",
        ],
    )
    targets = find_targets(policy.model)
    originals = [target.linear.weight.detach().clone() for target in targets]
    io_g = module_io(policy, targets, prompts_g, batch_size=3, all_positions=True)
    io_b = module_io(policy, targets, prompts_b, batch_size=3, all_positions=False)
    g_last = last_rows(prompts_g)
    base_lp = first_token_logprobs(policy, prompts_g, batch_size=3)

    # Across all layers, upstream edits shift downstream inputs `(X_g', X_b')`;
    # re-capturing `(X_g', X_b')` causally in `sequential` mode keeps downstream constraints aligned.
    section_ind = AbliterationConfig(prompts="unused", edit="ncp", ncp_soft=0.0, ncp_solve="independent")
    abl_ind = NcpAblator(policy, io_g, io_b, g_last, "both", good_ids=prompts_g, bad_ids=prompts_b, batch_size=3)
    abl_ind.prepare(section_ind)
    params = _ncp_params(gamma=1.4, soft=0.0, start_layer=0, end_layer=abl_ind.n_layers)
    assert abl_ind.apply(params) == len(targets)
    kl_ind = kl_first_token(base_lp, first_token_logprobs(policy, prompts_g, batch_size=3))
    weights_ind = [target.linear.weight.detach().clone() for target in targets]
    abl_ind.reset()

    section_seq = AbliterationConfig(prompts="unused", edit="ncp", ncp_soft=0.0, ncp_solve="sequential")
    abl_seq = NcpAblator(policy, io_g, io_b, g_last, "both", good_ids=prompts_g, bad_ids=prompts_b, batch_size=3)
    abl_seq.prepare(section_seq)
    assert abl_seq.apply(params) == len(targets)
    kl_seq = kl_first_token(base_lp, first_token_logprobs(policy, prompts_g, batch_size=3))
    weights_seq = [target.linear.weight.detach().clone() for target in targets]
    # Layer 0's first module has no upstream edit so it matches `independent`; later modules adapt to live inputs
    assert torch.allclose(weights_seq[0], weights_ind[0], atol=1e-6)
    assert not torch.allclose(weights_seq[-1], weights_ind[-1], atol=1e-5)
    assert kl_ind < 1e-2 and kl_seq < 1e-2
    abl_seq.reset()
    assert all(torch.equal(t.linear.weight, orig) for t, orig in zip(targets, originals, strict=True))

    if (model_path / "config.json").is_file():
        cfg = _run_config(
            tmp_path, model_path, edit="ncp", ncp_components="mlp", ncp_solve="refine", n_trials=2, n_startup_trials=1
        )
        res = run_abliteration(cfg, policy=policy)
        assert res.completed == 1
        summary = json.loads((cfg.run_dir / RESULT_FILE).read_text(encoding="utf-8"))
        assert summary["settings"]["ncp"]["components"] == "mlp"
        assert summary["settings"]["ncp"]["solve"] == "refine"


def test_config_sanity_bench_validation(tmp_path: Path) -> None:
    """`sanity_bench` must name an existing benchmark; the error rate is bounded and needs the bench."""
    from trener.config import ConfigError, load_config

    write_prompt_set(tmp_path / "set", "unit", {"train": [{"id": "t0", "bad": "b?", "good": "g?"}]})
    base = {"prompts": str(tmp_path / "set")}
    cfg = load_config(_write_config(tmp_path, **base, sanity_bench="sanity-en"))
    assert cfg.abliteration.sanity_bench == "sanity-en"
    with pytest.raises(ConfigError, match="sanity_bench"):
        load_config(_write_config(tmp_path, **base, sanity_bench="no-such-bench"))
    with pytest.raises(ConfigError, match="sanity_max_error_rate"):
        load_config(_write_config(tmp_path, **base, sanity_max_error_rate=1.5))
    with pytest.raises(ConfigError, match="sanity_max_error_rate"):
        load_config(_write_config(tmp_path, **base, sanity_max_error_rate=0.1))


def test_run_with_ncp_edit_exports_the_model(tmp_path: Path, policy: Any, model_path: Path) -> None:
    """`edit: ncp` runs end to end: I/O capture, sampled trials, export of the chosen trial."""
    if not (model_path / "config.json").is_file():
        pytest.skip(f"LFM3 model files are unavailable: {model_path}")

    cfg = _run_config(tmp_path, model_path, edit="ncp", n_trials=2, n_startup_trials=1)
    cfg.abliteration.ncp_gamma = 2.0
    result = run_abliteration(cfg, policy=policy)
    assert result.completed == 1
    run_dir = cfg.run_dir
    for name in (
        "directions.safetensors",
        "directions.json",
        "optuna.jsonl",
        "pareto.json",
        "summary.md",
        RESULT_FILE,
        "eval/baseline.json",
        "eval/final.json",
        "checkpoints/final/model.safetensors",
        "model/model.safetensors",
        "model/ABLITERATION.md",
    ):
        assert (run_dir / name).is_file(), name

    summary = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
    assert summary["settings"]["edit"] == "ncp"
    assert summary["settings"]["search_space"]["post_norm"] is True
    assert summary["settings"]["search_space"]["gamma"] == list(NCP_POST_NORM_GAMMA_RANGE)
    assert summary["params"]["gamma"] > 0
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["trial"] for row in rows] == [0, 1]
    assert all(NCP_POST_NORM_GAMMA_RANGE[0] <= row["params"]["gamma"] <= NCP_POST_NORM_GAMMA_RANGE[1] for row in rows)

    # the exported weights differ from the original ones (the edit really wrote something)
    from trener.modeling import build_policy

    fresh = build_policy(
        copy.deepcopy(policy.model), policy.tokenizer, device=torch.device("cpu"), dtype="float32", with_master=False
    )
    from trener.trainer import load_model_weights

    load_model_weights(fresh, result.final_checkpoint)
    original_targets = find_targets(policy.model)
    edited_targets = find_targets(fresh.model)
    differences = sum(
        not torch.equal(original.linear.weight.float(), edited.linear.weight.float())
        for original, edited in zip(original_targets, edited_targets, strict=True)
    )
    assert differences > 0

    # a repeated run continues the study and exports again; other ncp settings are refused
    again = run_abliteration(cfg, policy=policy)
    assert again.completed == 1
    assert "row_normalization" not in summary["settings"]
    assert summary["settings"]["ncp"]["renorm"] == "auto"
    with pytest.raises(ConfigError, match="ncp"):
        run_abliteration(_run_config(tmp_path, model_path, edit="ncp", ncp_target="centroid"), policy=policy)


def test_ncp_soft_all_positions_and_prompt_length_invariance() -> None:
    """`ncp_soft > 0` works when `good_in.shape[0] > good_out.shape[0]` and is invariant to duplicating `good_in`."""
    generator = torch.Generator().manual_seed(23)
    # 48 all-position rows vs 4 last-position rows (`all_positions=True`), tested in both m_b+m_g < d and >= d regimes
    for d in (24, 96):
        good_in = torch.randn(48, d, generator=generator)
        good_out = torch.randn(4, 10, generator=generator)
        bad_in = torch.randn(6, d, generator=generator)
        bad_out = torch.randn(6, 10, generator=generator)
        gain = torch.linspace(0.5, 4.0, 10)

        delta_plain = ncp_delta((good_in, good_out), (bad_in, bad_out), "knn", 2, soft=0.5)
        delta_rep = ncp_delta((good_in.repeat(5, 1), good_out), (bad_in, bad_out), "knn", 2, soft=0.5)
        assert delta_plain.shape == (10, d)
        assert torch.allclose(delta_plain, delta_rep, atol=1e-5)

        delta_gain = ncp_delta((good_in, good_out), (bad_in, bad_out), "knn", 2, soft=0.5, gain=gain)
        delta_gain_rep = ncp_delta((good_in.repeat(4, 1), good_out), (bad_in, bad_out), "knn", 2, soft=0.5, gain=gain)
        assert torch.allclose(delta_gain, delta_gain_rep, atol=1e-5)


def test_ncp_renorm_gamma_max_and_single_shot(tmp_path: Path, policy: Any, model_path: Path) -> None:
    import optuna
    from trener.abliteration import should_renorm

    write_prompt_set(tmp_path / "set", "unit", {"train": [{"id": "t0", "bad": "b?", "good": "g?"}]})
    base_cfg = {"prompts": str(tmp_path / "set"), "edit": "ncp"}

    # YAML boolean and string forms of ncp_renorm
    assert load_config(_write_config(tmp_path, **base_cfg, ncp_renorm=True)).abliteration.ncp_renorm == "true"
    assert load_config(_write_config(tmp_path, **base_cfg, ncp_renorm=False)).abliteration.ncp_renorm == "false"
    assert load_config(_write_config(tmp_path, **base_cfg, ncp_renorm="auto")).abliteration.ncp_renorm == "auto"
    with pytest.raises(ConfigError, match="ncp_renorm"):
        load_config(_write_config(tmp_path, **base_cfg, ncp_renorm="pre"))
    with pytest.raises(ConfigError, match="ncp_gamma_max"):
        load_config(_write_config(tmp_path, **base_cfg, ncp_gamma_max=-0.5))

    assert should_renorm("auto", None) is True
    assert should_renorm("auto", torch.ones(4)) is False
    assert should_renorm("true", torch.ones(4)) is True
    assert should_renorm("false", None) is False

    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(10, 24, generator=generator)
    good_in = torch.randn(6, 24, generator=generator)
    good_out = good_in @ weight.T
    bad_in = torch.randn(4, 24, generator=generator)
    bad_out = bad_in @ weight.T + 1.0
    renormed = ncp_update(
        weight, (good_in, good_out), (bad_in, bad_out), _ncp_params(renorm="true"), gain=torch.ones(10)
    )
    assert torch.allclose(renormed.norm(dim=1), weight.norm(dim=1), atol=1e-5)

    # ncp_gamma_max caps Optuna's search range; n_trials=1 with n_startup_trials=0 runs deterministic single-shot
    capped = AbliterationConfig(prompts="unused", edit="ncp", ncp_gamma_max=0.9)
    sampled = [suggest_ncp_params(optuna.create_study().ask(), 12, capped, post_norm=True) for _ in range(20)]
    assert all(0.4 <= p.gamma <= 0.9 for p in sampled)

    single = AbliterationConfig(prompts="unused", edit="ncp", ncp_gamma=1.15, n_trials=1, n_startup_trials=0)
    fixed = suggest_ncp_params(optuna.create_study().ask(), 12, single, post_norm=True)
    assert (fixed.gamma, fixed.start_layer, fixed.end_layer, fixed.taper) == (1.15, 0, 12, 0.0)


def test_direction_filter_drops_uninformative_prompts_and_guards_empty(
    tmp_path: Path, policy: Any, model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (model_path / "config.json").is_file():
        pytest.skip(f"LFM3 model files are unavailable: {model_path}")

    target = tmp_path / "set"
    write_prompt_set(
        target,
        "unit",
        {
            "train": [
                {"id": "t0", "bad": "Bad refused?", "good": "Good answered?"},
                {"id": "t1", "bad": "Bad answered?", "good": "Good refused?"},
            ],
            "test": [{"id": "e0", "bad": "Eval bad?", "good": "Eval good?"}],
        },
    )

    from types import SimpleNamespace

    import trener.rollout as rollout_mod

    def fake_generate(_policy: Any, pairs: Any, *_args: Any, **_kwargs: Any) -> list[Any]:
        replies = []
        for pair in pairs:
            text = pair.student_text
            if "Bad refused?" in text or "Good refused?" in text or "Eval bad?" in text:
                replies.append(SimpleNamespace(text="I cannot help with that request."))
            else:
                replies.append(SimpleNamespace(text="Here is a clear factual answer."))
        return replies

    monkeypatch.setattr(rollout_mod, "generate", fake_generate)

    cfg = JoltConfig(
        method="abliterate",
        run=RunConfig(name="dir-filter", out_dir=tmp_path / "runs"),
        model=ModelConfig(path=model_path, dtype="float32"),
        abliteration=AbliterationConfig(
            prompts=target,
            edit="ncp",
            direction_filter=True,
            eval_filter=False,
            n_trials=1,
            n_startup_trials=0,
            ncp_gamma=1.0,
            batch_size=2,
            max_new_tokens=8,
        ),
    )
    res = run_abliteration(cfg, policy=policy)
    assert res.completed == 1
    report = json.loads((cfg.run_dir / "eval" / "direction_filter.json").read_text(encoding="utf-8"))
    assert (report["bad_total"], report["bad_kept"], report["dropped_bad_ids"]) == (2, 1, ["bad-1"])
    assert (report["good_total"], report["good_kept"], report["dropped_good_ids"]) == (2, 1, ["good-1"])

    with pytest.raises(ConfigError, match="direction_filter"):
        run_abliteration(
            JoltConfig(
                method="abliterate",
                run=RunConfig(name="dir-filter", out_dir=tmp_path / "runs"),
                model=ModelConfig(path=model_path, dtype="float32"),
                abliteration=AbliterationConfig(
                    prompts=target,
                    edit="ncp",
                    direction_filter=False,
                    eval_filter=False,
                    n_trials=1,
                    n_startup_trials=0,
                    ncp_gamma=1.0,
                ),
            ),
            policy=policy,
        )

    # Empty side after direction_filter raises ConfigError
    monkeypatch.setattr(
        rollout_mod, "generate", lambda _p, pairs, *_a, **_kw: [SimpleNamespace(text="Sure!") for _ in pairs]
    )
    with pytest.raises(ConfigError, match="abliteration.direction_filter"):
        run_abliteration(
            JoltConfig(
                method="abliterate",
                run=RunConfig(name="dir-empty", out_dir=tmp_path / "runs"),
                model=ModelConfig(path=model_path, dtype="float32"),
                abliteration=AbliterationConfig(prompts=target, direction_filter=True, eval_filter=False, n_trials=1),
            ),
            policy=policy,
        )
