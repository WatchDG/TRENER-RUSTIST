"""Abliteration: ablation of refusal behavior from the weights (`method: abliterate`, `docs/10-abliteration.md`).

The implementation lives in the `trener/abliterations` package, one module per edit type:

* `abliterations.targets` — the projection modules every edit writes into, the activation and
  module-I/O captures;
* `abliterations.direction` — classic directional ablation (`edit: direction`);
* `abliterations.ncp` — nullspace-contrastive projection (`edit: ncp`, `specs/nullspace-contrastive.md`);
* `abliterations.ara` — Arbitrary-Rank Ablation (`edit: ara`);
* `abliterations.run` — the shared pipeline: baseline, eval filter, Optuna study, export.

This module re-exports the public names; import them from `trener.abliterations` in new code.
"""

from __future__ import annotations

from .abliterations import (
    COMPONENTS,
    EDIT_COMPONENTS,
    AblationTarget,
    decoder_layers,
    find_targets,
    last_rows,
    mean_residuals,
    module_io,
    refusal_directions,
    render_prompt,
    select_targets,
)
from .abliterations.ara import ARA_SEARCH_SPACE, AraAblator, AraParams, ara_optimize
from .abliterations.direction import (
    SEARCH_SPACE,
    AblationParams,
    Ablator,
    ComponentKernel,
    ablate_weight,
    layer_direction,
    suggest_params,
)
from .abliterations.ncp import (
    NCP_BASIS_MIN_CUTOFFS,
    NCP_EFFECTIVE_DIM_CUTOFF,
    NCP_FREE_FRACTION,
    NCP_GAMMA_RANGE,
    NCP_POST_NORM_GAMMA_RANGE,
    NCP_RENORM_MODES,
    NCP_SEARCH_SPACE,
    NCP_TAPER_RANGE,
    NcpAblator,
    NcpParams,
    basis_min_cutoff_for_dtype,
    is_single_shot_ncp,
    ncp_delta,
    ncp_gamma_bounds,
    ncp_layer_weight,
    ncp_params_from_dict,
    ncp_params_from_section,
    ncp_search_space,
    ncp_update,
    nullspace_basis,
    post_norm_rows,
    post_norm_target,
    renormalize_rows,
    should_renorm,
    suggest_ncp_params,
)
from .abliterations.run import (
    FINAL_CHECKPOINT,
    MODEL_DIR,
    NOTICE_FILE,
    RESULT_FILE,
    STUDY_FILE,
    Evaluator,
    TrialEval,
    export_model,
    run_abliteration,
    save_weights,
    select_trial,
    write_summary,
)
from .abliterations.targets import direction_stats

__all__ = [
    "COMPONENTS",
    "EDIT_COMPONENTS",
    "ARA_SEARCH_SPACE",
    "AblationParams",
    "AblationTarget",
    "Ablator",
    "AraAblator",
    "AraParams",
    "ComponentKernel",
    "Evaluator",
    "FINAL_CHECKPOINT",
    "MODEL_DIR",
    "NOTICE_FILE",
    "NCP_BASIS_MIN_CUTOFFS",
    "NCP_EFFECTIVE_DIM_CUTOFF",
    "NCP_FREE_FRACTION",
    "NCP_GAMMA_RANGE",
    "NCP_POST_NORM_GAMMA_RANGE",
    "NCP_RENORM_MODES",
    "NCP_SEARCH_SPACE",
    "NCP_TAPER_RANGE",
    "NcpAblator",
    "NcpParams",
    "RESULT_FILE",
    "SEARCH_SPACE",
    "STUDY_FILE",
    "TrialEval",
    "ablate_weight",
    "ara_optimize",
    "basis_min_cutoff_for_dtype",
    "decoder_layers",
    "direction_stats",
    "export_model",
    "find_targets",
    "is_single_shot_ncp",
    "last_rows",
    "layer_direction",
    "mean_residuals",
    "module_io",
    "ncp_delta",
    "ncp_gamma_bounds",
    "ncp_layer_weight",
    "ncp_params_from_dict",
    "ncp_params_from_section",
    "ncp_search_space",
    "ncp_update",
    "nullspace_basis",
    "post_norm_rows",
    "post_norm_target",
    "refusal_directions",
    "render_prompt",
    "renormalize_rows",
    "run_abliteration",
    "save_weights",
    "select_targets",
    "select_trial",
    "should_renorm",
    "suggest_ncp_params",
    "suggest_params",
    "write_summary",
]
